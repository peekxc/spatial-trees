//! Simplified Nearest-Ancestor Cover Tree for arbitrary metric spaces.
//!
//! Implements an arena-backed cover tree (Izbicki & Shelton 2015, refining
//! Beygelzimer–Kakade–Langford 2006) over any metric satisfying the triangle inequality
//! (Euclidean, $L_1$, $L_\infty$, Minkowski $L_p$, angular/cosine, and precomputed finite
//! metric matrices), with cached exact `max_dist`, dynamic `insert`/`remove`, $O(n)$ flat
//! arena compaction, and full [`MetricTree`] integration for dual-tree queries and MST.

use std::collections::{BTreeMap, BinaryHeap};

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

use crate::inspect::CoverTreeStructure;
use crate::knn_sink::{
    MinNodeEntry, TopKSink, encode_parent_dist, parent_dist_lower_bound, parent_dist_upper_bound,
};
use crate::metrics::{
    GeneralMetric, Precomputed, PreparedCoords, PreparedQuery, euclid_dist_sq_unrolled,
};
use crate::parallel::{build_csr_with_scratch, fill_knn_with_scratch, map_with_scratch};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, FlatMatrix, KnnResult, NULL_NODE, NodeId, PointId, TreeError,
    ensure_all_finite, ensure_u32_capacity, err_msg,
};

/// Metric specification supported by [`CoverTree`].
pub type CoverMetric = GeneralMetric;

/// Logical cover-tree node used for bulk build, dynamic updates, and invariant verification.
#[derive(Debug, Clone)]
struct LogicalNode {
    point_id: PointId,
    level: i32,
    parent: NodeId,
    children: Vec<NodeId>,
    duplicates: Vec<PointId>,
}

/// Compact 40-byte arena node exposed through [`MetricTree`] for zero-pointer-chasing passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverNode {
    /// Representative caller point ID for this node.
    pub point_id: PointId,
    /// Scale level $i$ (`i32::MIN` for explicit self-leaves).
    pub level: i32,
    /// Parent arena node ID (`NULL_NODE` for the root).
    pub parent: NodeId,
    /// Cached exact furthest descendant distance from `point_id`.
    pub max_dist: Distance,
    /// Start index into the flat `children_arena` slice.
    pub children_begin: u32,
    /// Exclusive end index into the flat `children_arena` slice.
    pub children_end: u32,
    /// Start index into the DFS-preorder `order` slice.
    pub points_begin: u32,
    /// Exclusive end index into the DFS-preorder `order` slice.
    pub points_end: u32,
    /// Cached distance `d(parent.point_id, point_id)` stored in tail padding for two-sided
    /// M-tree/Curtin triangle-inequality pruning (`0.0` for root and self-leaves).
    pub parent_dist: f32,
}

impl CoverNode {
    /// Returns `true` when this arena node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.children_begin == self.children_end
    }
}

/// Simplified Nearest-Ancestor Cover Tree over any metric space.
///
/// Maintains a logical cover hierarchy supporting dynamic `insert`/`remove` and an $O(n)$
/// compacted flat arena implementing [`MetricTree`] for fast dual-tree queries and MST.
#[derive(Debug, Clone)]
pub struct CoverTree {
    metric: CoverMetric,
    base: f64,
    inv_ln_base: f64,
    n_points: usize,
    dim: usize,
    /// Flat row-major `(n_points, dim)` coordinates in caller order (empty for `Precomputed`).
    coords: Vec<f64>,
    /// Pre-transformed coordinates for fast exact non-$L_p$ distance evaluation.
    prepared: PreparedCoords,
    /// Optional logical cover-tree nodes; dropped (`None`) after bulk build / `compact()` and
    /// reconstructed on demand only when dynamic `insert`/`remove` is invoked.
    logical: Option<Vec<LogicalNode>>,
    /// Number of logical cover nodes (arena nodes excluding explicit self-leaves).
    n_logical_nodes: usize,
    /// Compacted flat arena nodes for [`MetricTree`] traversals.
    arena: Vec<CoverNode>,
    /// Flat child-index storage referenced by `CoverNode::children_begin..children_end`.
    children_arena: Vec<NodeId>,
    /// Contiguous DFS-preorder caller point IDs referenced by `CoverNode::points_begin..points_end`.
    order: Vec<PointId>,
}

impl CoverTree {
    /// Bulk-constructs a Cover Tree from a 2D coordinate view `(n_points, dim)` under `metric`.
    #[cfg(feature = "ndarray")]
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: CoverMetric,
        base: f64,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        let coords = collect_rows(points)?;
        Self::build_validated(coords, n_points, dim, metric, base)
    }

    /// Bulk-constructs a Cover Tree from a flat row-major [`FlatMatrix`] without `ndarray`.
    pub fn build_flat(
        points: FlatMatrix<'_>,
        metric: CoverMetric,
        base: f64,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        ensure_all_finite(points.as_slice(), "points")?;
        Self::build_validated(points.as_slice().to_vec(), n_points, dim, metric, base)
    }

    fn build_validated(
        coords: Vec<f64>,
        n_points: usize,
        dim: usize,
        metric: CoverMetric,
        base: f64,
    ) -> Result<Self, TreeError> {
        validate_base(base)?;
        if matches!(metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "use CoverTree::from_precomputed for precomputed distance matrices".to_string(),
            ));
        }
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;
        metric.validate_points(&coords, dim)?;

        let prepared = PreparedCoords::build(&metric, &coords, n_points, dim);
        let mut tree = Self {
            metric,
            base,
            inv_ln_base: 1.0 / base.ln(),
            n_points,
            dim,
            coords,
            prepared,
            logical: None,
            n_logical_nodes: 0,
            arena: Vec::new(),
            children_arena: Vec::new(),
            order: Vec::new(),
        };
        if n_points > 0 {
            tree.rebuild_bulk();
        }
        Ok(tree)
    }

    /// Bulk-constructs a Cover Tree over an arbitrary finite metric space given by [`Precomputed`].
    pub fn from_precomputed(pre: Precomputed, base: f64) -> Result<Self, TreeError> {
        validate_base(base)?;
        let n_points = pre.len();
        ensure_u32_capacity(n_points)?;
        let mut tree = Self {
            metric: CoverMetric::Precomputed(pre),
            base,
            inv_ln_base: 1.0 / base.ln(),
            n_points,
            dim: 0,
            coords: Vec::new(),
            prepared: PreparedCoords::None,
            logical: None,
            n_logical_nodes: 0,
            arena: Vec::new(),
            children_arena: Vec::new(),
            order: Vec::new(),
        };
        if n_points > 0 {
            tree.rebuild_bulk();
        }
        Ok(tree)
    }

    /// Returns the scale base $b > 1$.
    #[inline]
    #[must_use]
    pub fn base(&self) -> f64 {
        self.base
    }

    /// Returns the representative center point ID of arena node `node`.
    #[inline]
    #[must_use]
    pub fn node_center(&self, node: NodeId) -> PointId {
        self.arena[node as usize].point_id
    }

    /// Returns a reference to the tree's metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> &CoverMetric {
        &self.metric
    }

    /// Returns the number of logical cover nodes (unique metric locations).
    #[inline]
    #[must_use]
    pub fn num_logical_nodes(&self) -> usize {
        self.n_logical_nodes
    }

    /// Returns the maximum depth of the logical cover tree (`0` when empty or a single node).
    #[must_use]
    pub fn height(&self) -> u32 {
        if self.n_logical_nodes <= 1 || self.arena.is_empty() {
            return 0;
        }
        let mut max_depth = 0u32;
        let mut stack = vec![(0usize, 0u32)];
        while let Some((aid, depth)) = stack.pop() {
            max_depth = max_depth.max(depth);
            let node = self.arena[aid];
            for &cid in
                &self.children_arena[node.children_begin as usize..node.children_end as usize]
            {
                if self.arena[cid as usize].level != i32::MIN {
                    stack.push((cid as usize, depth + 1));
                }
            }
        }
        max_depth
    }

    /// Returns `(min_level, max_level)` over logical cover nodes, or `None` when empty.
    #[must_use]
    pub fn level_range(&self) -> Option<(i32, i32)> {
        let mut iter = self
            .arena
            .iter()
            .filter(|n| n.level != i32::MIN)
            .map(|n| n.level);
        let first = iter.next()?;
        let (mut lo, mut hi) = (first, first);
        for lvl in iter {
            lo = lo.min(lvl);
            hi = hi.max(lvl);
        }
        Some((lo, hi))
    }

    /// Returns sorted `(level, count)` histogram of logical cover nodes per scale level.
    #[must_use]
    pub fn level_counts(&self) -> Vec<(i32, usize)> {
        let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
        for node in &self.arena {
            if node.level != i32::MIN {
                *counts.entry(node.level).or_insert(0) += 1;
            }
        }
        counts.into_iter().collect()
    }

    /// Returns the cached maximum distance from the root representative to any indexed point.
    #[inline]
    #[must_use]
    pub fn root_radius(&self) -> Distance {
        self.arena.first().map_or(0.0, |r| r.max_dist)
    }

    /// Returns the flat row-major `(n_points, dim)` coordinate buffer (empty for precomputed spaces).
    #[inline]
    #[must_use]
    pub fn coords(&self) -> &[f64] {
        &self.coords
    }

    /// Returns sorted caller point IDs belonging to the cover set $C_{\text{level}}$
    /// (the root plus every logical node at scale $\ge \text{level}$).
    #[must_use]
    pub fn net_at_level(&self, level: i32) -> Vec<PointId> {
        if self.arena.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<PointId> = self
            .arena
            .iter()
            .filter(|n| n.level != i32::MIN && (n.parent == NULL_NODE || n.level >= level))
            .map(|n| n.point_id)
            .collect();
        out.sort_unstable();
        out
    }

    /// Returns sorted caller point IDs forming an exact covering net at radius `radius`
    /// such that every indexed point lies within distance $\le \text{radius}$ of the returned net.
    pub fn net_at_radius(&self, radius: Distance) -> Result<Vec<PointId>, TreeError> {
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "radius must be non-negative and non-NaN",
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        if self.arena.is_empty() {
            return Ok(Vec::new());
        }
        if radius == 0.0 {
            let mut out: Vec<PointId> = self
                .arena
                .iter()
                .filter(|n| n.level != i32::MIN)
                .map(|n| n.point_id)
                .collect();
            out.sort_unstable();
            return Ok(out);
        }
        let mut out = Vec::new();
        let mut stack = vec![0usize];
        while let Some(aid) = stack.pop() {
            let u = self.arena[aid];
            out.push(u.point_id);
            if u.max_dist > radius {
                for &cid in &self.children_arena[u.children_begin as usize..u.children_end as usize]
                {
                    if self.arena[cid as usize].level != i32::MIN {
                        stack.push(cid as usize);
                    }
                }
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// Returns the compacted arena nodes slice.
    #[inline]
    #[must_use]
    pub fn arena_nodes(&self) -> &[CoverNode] {
        &self.arena
    }

    /// Evaluates the exact distance between two indexed point IDs in `self`.
    #[inline]
    #[must_use]
    pub fn distance_ids(&self, a: PointId, b: PointId) -> Distance {
        if a == b {
            return 0.0;
        }
        if self.prepared.is_active() {
            return self.prepared.dist_pair(a, &self.prepared, b);
        }
        match &self.metric {
            CoverMetric::Precomputed(pre) => pre.distance_ids(a, b),
            CoverMetric::Euclidean => {
                euclid_dist_sq_unrolled(self.coord_slice(a), self.coord_slice(b)).sqrt()
            }
            _ => self
                .metric
                .coord_distance(self.coord_slice(a), self.coord_slice(b)),
        }
    }

    /// Evaluates the exact distance between indexed point `id` and an external coordinate query.
    #[inline]
    #[must_use]
    pub fn distance_to_point(&self, id: PointId, query: &[f64]) -> Distance {
        if matches!(self.metric, CoverMetric::Euclidean) {
            euclid_dist_sq_unrolled(self.coord_slice(id), query).sqrt()
        } else {
            self.metric.coord_distance(self.coord_slice(id), query)
        }
    }

    #[inline]
    fn distance_to_prepared_query(
        &self,
        id: PointId,
        query: &[f64],
        p_query: &PreparedQuery,
    ) -> Distance {
        if self.prepared.is_active() {
            self.prepared.dist_prepared_query(id, p_query)
        } else if matches!(self.metric, CoverMetric::Euclidean) {
            euclid_dist_sq_unrolled(self.coord_slice(id), query).sqrt()
        } else {
            self.metric.coord_distance(self.coord_slice(id), query)
        }
    }

    #[inline]
    fn coord_slice(&self, id: PointId) -> &[f64] {
        let start = id as usize * self.dim;
        &self.coords[start..start + self.dim]
    }

    /// Dynamically inserts `(m, dim)` coordinate points and compacts the arena once.
    ///
    /// Single-point insertion is simply a `(1, dim)` view.
    #[cfg(feature = "ndarray")]
    pub fn insert(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<PointId>, TreeError> {
        let (m, q_dim) = points.dim();
        let new_coords = collect_rows(points)?;
        self.insert_slice(&new_coords, m, q_dim)
    }

    /// Dynamically inserts coordinate points from a [`FlatMatrix`] and compacts the arena once.
    pub fn insert_flat(&mut self, points: FlatMatrix<'_>) -> Result<Vec<PointId>, TreeError> {
        let (m, q_dim) = points.dim();
        ensure_all_finite(points.as_slice(), "points")?;
        self.insert_slice(points.as_slice(), m, q_dim)
    }

    fn insert_slice(
        &mut self,
        new_coords: &[f64],
        m: usize,
        q_dim: usize,
    ) -> Result<Vec<PointId>, TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "dynamic insert is not supported for Precomputed cover trees".to_string(),
            ));
        }
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        self.metric.validate_points(new_coords, q_dim)?;
        ensure_u32_capacity(self.n_points + m)?;
        if m == 0 {
            return Ok(Vec::new());
        }

        self.ensure_logical();
        let mut ids = Vec::with_capacity(m);
        for i in 0..m {
            let pt = &new_coords[i * self.dim..(i + 1) * self.dim];
            ids.push(self.insert_one_logical(pt));
        }
        self.compact_from_logical();
        self.recompute_arena_max_dists();
        Ok(ids)
    }

    fn insert_one_logical(&mut self, point: &[f64]) -> PointId {
        let new_id = self.n_points as PointId;
        self.coords.extend_from_slice(point);
        self.prepared.push_point(point);
        self.n_points += 1;

        if self.logical_ref().is_empty() {
            self.logical_mut().push(LogicalNode {
                point_id: new_id,
                level: 0,
                parent: NULL_NODE,
                children: Vec::new(),
                duplicates: Vec::new(),
            });
            return new_id;
        }

        let root_pid = self.logical_ref()[0].point_id;
        let root_dist = self.distance_ids(root_pid, new_id);
        if root_dist == 0.0 {
            self.logical_mut()[0].duplicates.push(new_id);
            return new_id;
        }
        let root_lvl = self.logical_ref()[0].level;
        if root_dist > self.scale(root_lvl) {
            self.logical_mut()[0].level = self.ceil_level(root_dist);
        }
        self.insert_point_into_subtree(0, new_id);
        new_id
    }

    /// Dynamically removes one or more unique point IDs and compacts the arena once.
    ///
    /// Surviving point IDs shift downward to stay dense in `0..n_points`.
    pub fn remove(&mut self, indices: &[PointId]) -> Result<(), TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "dynamic remove is not supported for Precomputed cover trees".to_string(),
            ));
        }
        if indices.is_empty() {
            return Ok(());
        }
        for &pid in indices {
            if pid as usize >= self.n_points {
                return Err(TreeError::InvalidParameter(format!(
                    "point_id {pid} out of range for n_points={}",
                    self.n_points
                )));
            }
        }
        let mut sorted: Vec<PointId> = indices.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        for pair in sorted.windows(2) {
            if pair[0] == pair[1] {
                return Err(TreeError::InvalidParameter(format!(
                    "duplicate point_id {} in remove",
                    pair[0]
                )));
            }
        }
        if sorted.len() == self.n_points {
            self.coords.clear();
            self.prepared.clear();
            self.n_points = 0;
            self.logical = None;
            self.n_logical_nodes = 0;
            self.arena.clear();
            self.children_arena.clear();
            self.order.clear();
            return Ok(());
        }
        self.ensure_logical();
        for pid in sorted {
            self.remove_one_logical(pid)?;
        }
        self.compact_from_logical();
        self.recompute_arena_max_dists();
        Ok(())
    }

    fn remove_one_logical(&mut self, point_id: PointId) -> Result<(), TreeError> {
        let idx = point_id as usize;
        let start = idx * self.dim;
        self.coords.drain(start..start + self.dim);
        self.prepared.remove_point(idx);
        self.n_points -= 1;

        if self.n_points == 0 {
            self.logical = None;
            self.n_logical_nodes = 0;
            self.arena.clear();
            self.children_arena.clear();
            self.order.clear();
            return Ok(());
        }

        if let Some((owner_idx, dup_pos)) = self.find_duplicate_owner(point_id) {
            self.logical_mut()[owner_idx].duplicates.remove(dup_pos);
            self.shift_point_ids_after_removal(point_id);
            return Ok(());
        }

        let target_node = self
            .logical_ref()
            .iter()
            .position(|n| n.point_id == point_id)
            .ok_or_else(|| {
                TreeError::InvariantViolation(format!("point_id {point_id} missing from tree"))
            })?;

        if target_node == 0 {
            if let Some(replacement) = self.logical_mut()[0].duplicates.pop() {
                self.logical_mut()[0].point_id = replacement;
                self.shift_point_ids_after_removal(point_id);
                return Ok(());
            }
            self.rebuild_logical_only();
            return Ok(());
        }

        if let Some(replacement) = self.logical_mut()[target_node].duplicates.pop() {
            self.logical_mut()[target_node].point_id = replacement;
            self.shift_point_ids_after_removal(point_id);
            return Ok(());
        }

        let mut orphaned = Vec::new();
        self.collect_subtree_points(target_node as NodeId, &mut orphaned);
        orphaned.retain(|&pid| pid != point_id);

        let parent_id = self.logical_ref()[target_node].parent as usize;
        self.logical_mut()[parent_id]
            .children
            .retain(|&c| c as usize != target_node);

        self.shift_point_ids_after_removal(point_id);
        for pid in &mut orphaned {
            if *pid > point_id {
                *pid -= 1;
            }
        }
        self.prune_unreachable_logical_nodes();

        for pid in orphaned {
            let root_pid = self.logical_ref()[0].point_id;
            let root_dist = self.distance_ids(root_pid, pid);
            let root_lvl = self.logical_ref()[0].level;
            if root_dist > self.scale(root_lvl) {
                self.logical_mut()[0].level = self.ceil_level(root_dist);
            }
            self.insert_point_into_subtree(0, pid);
        }
        Ok(())
    }

    /// Rebuilds the flat contiguous [`MetricTree`] arena in $O(n)$ DFS preorder and releases
    /// any auxiliary dynamic-mutation heap graph.
    pub fn compact(&mut self) {
        if self.logical.is_some() {
            self.compact_from_logical();
            self.recompute_arena_max_dists();
            self.logical = None;
        }
    }

    /// Verifies all four cover-tree invariants (nesting, covering, sibling separation,
    /// nearest-ancestor, and exact `max_dist` bounds) directly over the compacted arena.
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        if self.arena.is_empty() {
            return Ok(());
        }
        let tol = 1e-10;
        let geo_factor = self.base / (self.base - 1.0);
        let mut proper_children: Vec<NodeId> = Vec::with_capacity(16);

        for (aid, u) in self.arena.iter().enumerate() {
            if u.level == i32::MIN {
                continue;
            }
            let cover_r = self.scale(u.level);
            proper_children.clear();
            for &cid in &self.children_arena[u.children_begin as usize..u.children_end as usize] {
                if self.arena[cid as usize].level != i32::MIN {
                    proper_children.push(cid);
                }
            }

            // 1. Nesting & Covering for every proper child.
            for &cid in &proper_children {
                let c = self.arena[cid as usize];
                if c.level >= u.level {
                    return Err(TreeError::InvariantViolation(format!(
                        "nesting violated: child {cid} level {} >= parent {aid} level {}",
                        c.level, u.level
                    )));
                }
                let d_pc = self.distance_ids(u.point_id, c.point_id);
                if d_pc > cover_r * (1.0 + tol) + tol {
                    return Err(TreeError::InvariantViolation(format!(
                        "covering violated: d({aid}, {cid}) = {d_pc} > b^{} = {cover_r}",
                        u.level
                    )));
                }
            }

            // 2. Sibling Separation at matching scale levels.
            for i in 0..proper_children.len() {
                let ci = self.arena[proper_children[i] as usize];
                for j in (i + 1)..proper_children.len() {
                    let cj = self.arena[proper_children[j] as usize];
                    if ci.level == cj.level {
                        let sep = self.scale(ci.level);
                        let d_ij = self.distance_ids(ci.point_id, cj.point_id);
                        if d_ij + tol < sep * (1.0 - tol) {
                            return Err(TreeError::InvariantViolation(format!(
                                "separation violated: siblings ({}, {}) at level {} have d={d_ij} < {sep}",
                                proper_children[i], proper_children[j], ci.level
                            )));
                        }
                    }
                }
            }

            // 3. Nearest-Ancestor among same-scale siblings.
            for &cid in &proper_children {
                let c = self.arena[cid as usize];
                let c_pts = &self.order[c.points_begin as usize..c.points_end as usize];
                for &q in c_pts {
                    let d_cq = self.distance_ids(c.point_id, q);
                    for &sid in &proper_children {
                        if sid == cid {
                            continue;
                        }
                        let s = self.arena[sid as usize];
                        if s.level == c.level {
                            let d_sq = self.distance_ids(s.point_id, q);
                            if d_cq > d_sq + 1e-9 {
                                return Err(TreeError::InvariantViolation(format!(
                                    "nearest-ancestor violated: point {q} in child {cid} (d={d_cq}) closer to sibling {sid} (d={d_sq})"
                                )));
                            }
                        }
                    }
                }
            }

            // 4. Exact `max_dist` soundness and geometric upper bound.
            let mut exact_max = 0.0_f64;
            for &q in &self.order[u.points_begin as usize..u.points_end as usize] {
                exact_max = exact_max.max(self.distance_ids(u.point_id, q));
            }
            if u.max_dist + tol < exact_max {
                return Err(TreeError::InvariantViolation(format!(
                    "max_dist underestimates subtree at node {aid}: {} < {exact_max}",
                    u.max_dist
                )));
            }
            let geo_bound = geo_factor * cover_r;
            if u.max_dist > geo_bound * (1.0 + 1e-6) + 1e-9 {
                return Err(TreeError::InvariantViolation(format!(
                    "max_dist exceeds geometric bound at node {aid}: {} > {geo_bound}",
                    u.max_dist
                )));
            }
        }
        Ok(())
    }

    /// Computes exact $k$ nearest neighbors for coordinate `queries` of shape `(m, dim)`.
    #[cfg(feature = "ndarray")]
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        self.query_knn_approx(queries, k, 0.0)
    }

    /// Computes exact (`eps = 0.0`) or $(1 + \varepsilon)$-approximate $k$ nearest neighbors
    /// for coordinate `queries` of shape `(m, dim)`.
    #[cfg(feature = "ndarray")]
    pub fn query_knn_approx(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.query_knn_approx_slice(&q_coords, num_queries, q_dim, k, eps)
    }

    /// Computes exact (`eps = 0.0`) or $(1 + \varepsilon)$-approximate $k$-NN over a [`FlatMatrix`].
    pub fn query_knn_approx_flat(
        &self,
        queries: FlatMatrix<'_>,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        ensure_all_finite(queries.as_slice(), "points")?;
        self.query_knn_approx_slice(queries.as_slice(), num_queries, q_dim, k, eps)
    }

    fn validate_coord_queries(
        &self,
        q_coords: &[f64],
        q_dim: usize,
        op_err: &str,
    ) -> Result<(), TreeError> {
        if matches!(self.metric, CoverMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(op_err.to_string()));
        }
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        self.metric.validate_points(q_coords, q_dim)
    }

    fn validate_radius_queries(
        &self,
        q_coords: &[f64],
        q_dim: usize,
        radius: Distance,
        op_err: &str,
    ) -> Result<(), TreeError> {
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "radius must be non-negative and non-NaN",
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        self.validate_coord_queries(q_coords, q_dim, op_err)
    }

    fn query_knn_approx_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        q_dim: usize,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "eps must be finite and >= 0",
                "eps must be finite and >= 0, got {eps}"
            )));
        }
        self.validate_coord_queries(
            q_coords,
            q_dim,
            "coordinate query_knn is not available for Precomputed trees; use dual_knn",
        )?;
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(num_queries, k_eff));
        }

        let approx = 1.0 + eps;
        let (indices, distances) = fill_knn_with_scratch(
            num_queries,
            k_eff,
            || {
                (
                    TopKSink::new(k_eff),
                    BinaryHeap::<MinNodeEntry>::with_capacity(64),
                    PreparedQuery::default(),
                )
            },
            |(sink, pq, p_query), qi, idx_row, dist_row| {
                let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                self.prepared.prepare_query(q, p_query);
                self.knn_single(q, p_query, approx, sink, pq);
                sink.write_sorted(idx_row, dist_row);
            },
        );

        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Counts reference points within closed radius `radius` ($d(q, x) \le r$) for each query row
    /// using whole-subtree acceptance without materializing CSR neighbor arrays.
    #[cfg(feature = "ndarray")]
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.count_radius_slice(&q_coords, num_queries, q_dim, radius)
    }

    /// Counts reference points within closed radius `radius` over a [`FlatMatrix`].
    pub fn count_radius_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        ensure_all_finite(queries.as_slice(), "points")?;
        self.count_radius_slice(queries.as_slice(), num_queries, q_dim, radius)
    }

    fn count_radius_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        q_dim: usize,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        self.validate_radius_queries(
            q_coords,
            q_dim,
            radius,
            "coordinate count_radius is not available for Precomputed trees",
        )?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(vec![0; num_queries]);
        }

        let counts = map_with_scratch(
            num_queries,
            || {
                (
                    Vec::<(NodeId, Distance)>::with_capacity(64),
                    PreparedQuery::default(),
                )
            },
            |(stack, p_query), qi| {
                let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                self.prepared.prepare_query(q, p_query);
                self.count_radius_single(q, p_query, radius, stack)
            },
        );
        Ok(counts)
    }

    /// Computes all neighbors within closed radius `radius` ($d(q, x) \le r$) for coordinate queries.
    #[cfg(feature = "ndarray")]
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.query_radius_slice(&q_coords, num_queries, q_dim, radius)
    }

    /// Computes all neighbors within closed radius `radius` over a [`FlatMatrix`].
    pub fn query_radius_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        ensure_all_finite(queries.as_slice(), "points")?;
        self.query_radius_slice(queries.as_slice(), num_queries, q_dim, radius)
    }

    fn query_radius_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        q_dim: usize,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        self.validate_radius_queries(
            q_coords,
            q_dim,
            radius,
            "coordinate query_radius is not available for Precomputed trees; use dual_radius",
        )?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        Ok(build_csr_with_scratch(
            num_queries,
            || {
                (
                    Vec::<(NodeId, Distance)>::with_capacity(64),
                    PreparedQuery::default(),
                )
            },
            |(stack, p_query), qi, hits| {
                let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                self.prepared.prepare_query(q, p_query);
                self.radius_single(q, p_query, radius, stack, hits);
            },
        ))
    }

    /// Exports a read-only structural snapshot of the logical cover hierarchy for visualization.
    #[must_use]
    pub fn structure(&self) -> CoverTreeStructure {
        let n_nodes = self.n_logical_nodes;
        let mut arena_to_log = vec![NULL_NODE; self.arena.len()];
        let mut point_ids = Vec::with_capacity(n_nodes);
        let mut parent = Vec::with_capacity(n_nodes);
        let mut level = Vec::with_capacity(n_nodes);
        let mut max_dist = Vec::with_capacity(n_nodes);
        let mut counts = Vec::with_capacity(n_nodes);

        for (aid, u) in self.arena.iter().enumerate() {
            if u.level == i32::MIN {
                continue;
            }
            let lid = point_ids.len() as NodeId;
            arena_to_log[aid] = lid;
            point_ids.push(u.point_id);
            let p_lid = if u.parent == NULL_NODE {
                NULL_NODE
            } else {
                arena_to_log[u.parent as usize]
            };
            parent.push(p_lid);
            level.push(u.level);
            max_dist.push(u.max_dist);
            counts.push(u.points_end - u.points_begin);
        }

        CoverTreeStructure {
            n_points: self.n_points,
            dim: self.dim,
            n_nodes,
            base: self.base,
            point_ids,
            parent,
            level,
            max_dist,
            counts,
            points: self.coords.clone(),
        }
    }

    #[inline]
    fn scale(&self, level: i32) -> Distance {
        self.base.powi(level)
    }

    #[inline]
    fn ceil_level(&self, dist: Distance) -> i32 {
        if dist <= 0.0 {
            return 0;
        }
        let mut lvl = (dist.ln() * self.inv_ln_base).ceil() as i32;
        while self.scale(lvl) < dist {
            lvl += 1;
        }
        lvl
    }

    #[inline]
    fn strict_below_level(&self, dist: Distance, upper_exclusive: i32) -> i32 {
        let mut lvl = ((dist.ln() * self.inv_ln_base).ceil() as i32 - 1).min(upper_exclusive - 1);
        while self.scale(lvl) >= dist {
            lvl -= 1;
        }
        lvl
    }

    #[inline]
    fn logical_ref(&self) -> &[LogicalNode] {
        self.logical.as_deref().unwrap_or(&[])
    }

    #[inline]
    fn logical_mut(&mut self) -> &mut Vec<LogicalNode> {
        self.logical.get_or_insert_with(Vec::new)
    }

    /// Reconstructs the mutable `logical` cover hierarchy from the compacted flat arena on
    /// demand when dynamic `insert`/`remove` is invoked after a bulk build.
    fn ensure_logical(&mut self) {
        if self.logical.is_some() {
            return;
        }
        if self.arena.is_empty() {
            self.logical = Some(Vec::new());
            return;
        }
        let mut arena_to_log = vec![NULL_NODE; self.arena.len()];
        let mut nodes = Vec::with_capacity(self.n_logical_nodes);
        for (aid, u) in self.arena.iter().enumerate() {
            if u.level == i32::MIN {
                continue;
            }
            let lid = nodes.len() as NodeId;
            arena_to_log[aid] = lid;
            let p_lid = if u.parent == NULL_NODE {
                NULL_NODE
            } else {
                arena_to_log[u.parent as usize]
            };
            let duplicates = if u.is_leaf() {
                self.order[u.points_begin as usize + 1..u.points_end as usize].to_vec()
            } else {
                let self_leaf = self.arena[self.children_arena[u.children_begin as usize] as usize];
                self.order[self_leaf.points_begin as usize + 1..self_leaf.points_end as usize]
                    .to_vec()
            };
            nodes.push(LogicalNode {
                point_id: u.point_id,
                level: u.level,
                parent: p_lid,
                children: Vec::new(),
                duplicates,
            });
            if p_lid != NULL_NODE {
                nodes[p_lid as usize].children.push(lid);
            }
        }
        self.logical = Some(nodes);
    }

    /// Top-down batch nearest-ancestor cover tree construction (exact 4-invariant build) using
    /// flat single-allocation scratch buffers and intrusive child/duplicate lists.
    fn rebuild_bulk(&mut self) {
        self.logical = None;
        self.arena.clear();
        self.children_arena.clear();
        self.order.clear();
        self.n_logical_nodes = 0;
        if self.n_points == 0 {
            return;
        }

        let n = self.n_points;
        let mut work = FlatBuildScratch::with_capacity(n.saturating_sub(1));
        let mut max_d = 0.0_f64;
        for pid in 1..n as PointId {
            let d = self.distance_ids(0, pid);
            if d > max_d {
                max_d = d;
            }
            work.candidates.push((d, pid));
        }
        let root_level = if max_d > 0.0 {
            self.ceil_level(max_d)
        } else {
            0
        };

        let mut graph = FlatCoverGraph::with_capacity(n);
        let root_id = graph.push_node(0, root_level, 0.0);
        self.build_flat_subtree(&mut graph, &mut work, root_id, root_level, 0, n - 1);
        // Drop partitioning scratch BEFORE allocating the compacted arena to minimize peak heap.
        drop(work);

        self.compact_from_flat(&graph);
        drop(graph);
        self.recompute_arena_max_dists();
    }

    fn rebuild_logical_only(&mut self) {
        self.rebuild_bulk();
        self.ensure_logical();
    }

    fn build_flat_subtree(
        &self,
        graph: &mut FlatCoverGraph,
        work: &mut FlatBuildScratch,
        node_id: NodeId,
        mut cur_level: i32,
        begin: usize,
        mut end: usize,
    ) {
        let center_pid = graph.node_pid[node_id as usize];

        loop {
            // Separate exact zero-distance duplicates in-place and find farthest candidate
            // using cached distances to `center_pid` (zero recomputation, zero allocation).
            let mut max_d = 0.0_f64;
            let mut write = begin;
            for read in begin..end {
                let (d, pid) = work.candidates[read];
                if d == 0.0 {
                    graph.push_dup(node_id, pid);
                } else {
                    if d > max_d {
                        max_d = d;
                    }
                    work.candidates[write] = (d, pid);
                    write += 1;
                }
            }
            end = write;
            if begin == end {
                return;
            }

            // Compress directly to the highest scale j < cur_level with b^j < max_d.
            let child_level = self.strict_below_level(max_d, cur_level);
            let sep = self.scale(child_level);

            // Order by descending distance from center (farthest-first Gonzalez net).
            work.candidates[begin..end]
                .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            work.lm_pids.clear();
            work.lm_nodes.clear();
            work.lm_d_center.clear();
            work.non_lm.clear();
            work.lm_pids.push(center_pid);
            work.lm_nodes.push(node_id);
            work.lm_d_center.push(0.0);

            for idx in begin..end {
                let (d_c, pid) = work.candidates[idx];
                // Fast path: `center_pid` already covers `pid` at scale `sep`.
                if d_c <= sep {
                    work.non_lm.push((pid, d_c, 0, d_c, 1));
                    continue;
                }
                let mut is_far = true;
                let mut best_k = 0u32;
                let mut best_d = d_c;
                let n_lm = work.lm_pids.len();
                let mut checked = n_lm as u32;
                for k in 1..n_lm {
                    // Triangle-inequality skip: if |d(c, l_k) - d(c, pid)| > sep then d(l_k, pid) > sep.
                    let lb = (d_c - work.lm_d_center[k]).abs();
                    if lb > sep && lb >= best_d {
                        continue;
                    }
                    let d = self.distance_ids(work.lm_pids[k], pid);
                    if d < best_d {
                        best_d = d;
                        best_k = k as u32;
                    }
                    if d <= sep {
                        is_far = false;
                        checked = (k + 1) as u32;
                        break;
                    }
                }
                if is_far {
                    let cid = graph.push_node(pid, child_level, encode_parent_dist(d_c));
                    graph.push_child(node_id, cid);
                    work.lm_pids.push(pid);
                    work.lm_nodes.push(cid);
                    work.lm_d_center.push(d_c);
                } else {
                    work.non_lm.push((pid, d_c, best_k, best_d, checked));
                }
            }

            // Finish nearest-ancestor assignment over landmarks not yet checked for each point,
            // caching exact `best_d` so child levels never recompute center distances.
            let total_lm = work.lm_pids.len();
            work.bucket_counts.clear();
            work.bucket_counts.resize(total_lm, 0);
            for i in 0..work.non_lm.len() {
                let (pid, d_c, mut best_k, mut best_d, checked) = work.non_lm[i];
                for k in checked as usize..total_lm {
                    if (d_c - work.lm_d_center[k]).abs() >= best_d {
                        continue;
                    }
                    let d = self.distance_ids(work.lm_pids[k], pid);
                    if d < best_d {
                        best_d = d;
                        best_k = k as u32;
                    }
                }
                work.non_lm[i].2 = best_k;
                work.non_lm[i].3 = best_d;
                work.bucket_counts[best_k as usize] += 1;
            }

            // Partition non-landmarks into contiguous sub-slices of `work.candidates[begin..]`
            // via single-pass counting sort through `work.scratch`.
            work.bucket_offsets.clear();
            work.bucket_offsets.reserve(total_lm + 1);
            let mut cursor = begin;
            for k in 0..total_lm {
                work.bucket_offsets.push(cursor);
                cursor += work.bucket_counts[k];
            }
            work.bucket_offsets.push(cursor);
            let total_end = cursor;

            let self_end = work.bucket_offsets[1];
            let task_base = work.task_stack.len();
            for k in 1..total_lm {
                let b_lo = work.bucket_offsets[k];
                let b_hi = work.bucket_offsets[k + 1];
                if b_lo < b_hi {
                    work.task_stack.push((work.lm_nodes[k], b_lo, b_hi));
                }
            }

            for &(pid, _, best_k, best_d, _) in &work.non_lm {
                let slot = work.bucket_offsets[best_k as usize];
                work.bucket_offsets[best_k as usize] = slot + 1;
                work.scratch[slot] = (best_d, pid);
            }
            work.candidates[begin..total_end].copy_from_slice(&work.scratch[begin..total_end]);

            // Recurse on each newly created non-empty child landmark.
            let n_tasks = work.task_stack.len() - task_base;
            for t in 0..n_tasks {
                let (cid, c_begin, c_end) = work.task_stack[task_base + t];
                self.build_flat_subtree(graph, work, cid, child_level, c_begin, c_end);
            }
            work.task_stack.truncate(task_base);

            // Points closest to `node_id` continue at scale `child_level`.
            end = self_end;
            cur_level = child_level;
            if begin == end {
                return;
            }
        }
    }

    /// Rebuilds a single logical subtree during dynamic `insert` sibling rebalancing using the
    /// shared flat builder (avoiding duplicated build logic).
    fn build_subtree_into_logical(
        &mut self,
        root_log_id: NodeId,
        level: i32,
        cands: &[(Distance, PointId)],
    ) {
        if cands.is_empty() {
            return;
        }
        let center_pid = self.logical_ref()[root_log_id as usize].point_id;
        let mut graph = FlatCoverGraph::with_capacity(cands.len() + 1);
        let g_root = graph.push_node(center_pid, level, 0.0);
        let mut work = FlatBuildScratch::with_capacity(cands.len());
        work.candidates.extend_from_slice(cands);
        self.build_flat_subtree(&mut graph, &mut work, g_root, level, 0, cands.len());
        drop(work);

        // Splice `graph` (rooted at `g_root = 0`) into `self.logical` rooted at `root_log_id`.
        let n_g = graph.node_pid.len();
        let mut g_to_log = vec![NULL_NODE; n_g];
        g_to_log[0] = root_log_id;

        let mut stack = vec![0u32];
        let mut child_buf = Vec::with_capacity(16);
        while let Some(gid) = stack.pop() {
            let lid = g_to_log[gid as usize];
            // Attach duplicates.
            let mut d_slot = graph.first_dup[gid as usize];
            while d_slot != NULL_NODE {
                let (dpid, nxt) = graph.dup_items[d_slot as usize];
                self.logical_mut()[lid as usize].duplicates.push(dpid);
                d_slot = nxt;
            }
            // Collect proper children in original creation order.
            child_buf.clear();
            let mut c = graph.first_child[gid as usize];
            while c != NULL_NODE {
                child_buf.push(c);
                c = graph.next_sibling[c as usize];
            }
            child_buf.reverse();
            for &gc in &child_buf {
                let new_lid = self.logical_ref().len() as NodeId;
                g_to_log[gc as usize] = new_lid;
                self.logical_mut().push(LogicalNode {
                    point_id: graph.node_pid[gc as usize],
                    level: graph.node_level[gc as usize],
                    parent: lid,
                    children: Vec::new(),
                    duplicates: Vec::new(),
                });
                self.logical_mut()[lid as usize].children.push(new_lid);
                stack.push(gc);
            }
        }
    }

    fn insert_point_into_subtree(&mut self, node_id: NodeId, new_pid: PointId) {
        let mut cur = node_id;
        loop {
            let center_pid = self.logical_ref()[cur as usize].point_id;
            let d_center = self.distance_ids(center_pid, new_pid);
            if d_center == 0.0 {
                self.logical_mut()[cur as usize].duplicates.push(new_pid);
                return;
            }

            // Find the nearest child that covers `new_pid` at its scale.
            let children_snapshot = self.logical_ref()[cur as usize].children.clone();
            let mut best_child: Option<(Distance, NodeId)> = None;
            for &cid in &children_snapshot {
                let (c_pid, c_lvl) = {
                    let c = &self.logical_ref()[cid as usize];
                    (c.point_id, c.level)
                };
                let d_c = self.distance_ids(c_pid, new_pid);
                if d_c == 0.0 {
                    self.logical_mut()[cid as usize].duplicates.push(new_pid);
                    return;
                }
                if d_c <= self.scale(c_lvl) {
                    let is_better = best_child.is_none_or(|(bd, _)| d_c < bd);
                    if is_better {
                        best_child = Some((d_c, cid));
                    }
                }
            }

            if let Some((d_best, best_cid)) = best_child
                && d_best < d_center
            {
                cur = best_cid;
                continue;
            }

            // Choose the highest child level j < cur.level where new_pid is strictly separated
            // from cur and from all existing children at level j.
            let cur_level = self.logical_ref()[cur as usize].level;
            let mut min_sep_dist = d_center;
            for &cid in &children_snapshot {
                let c_pid = self.logical_ref()[cid as usize].point_id;
                let d_c = self.distance_ids(c_pid, new_pid);
                min_sep_dist = min_sep_dist.min(d_c);
            }
            let new_level = self.strict_below_level(min_sep_dist, cur_level);
            let new_nid = self.logical_ref().len() as NodeId;
            self.logical_mut().push(LogicalNode {
                point_id: new_pid,
                level: new_level,
                parent: cur,
                children: Vec::new(),
                duplicates: Vec::new(),
            });
            self.logical_mut()[cur as usize].children.push(new_nid);

            // Rebalance any same-level siblings whose descendants are strictly closer to `new_pid`.
            self.rebalance_same_level_siblings(cur, new_nid, new_level);
            return;
        }
    }

    fn rebalance_same_level_siblings(&mut self, parent: NodeId, new_nid: NodeId, level: i32) {
        let new_pid = self.logical_ref()[new_nid as usize].point_id;
        let siblings: Vec<NodeId> = self.logical_ref()[parent as usize]
            .children
            .iter()
            .copied()
            .filter(|&cid| cid != new_nid && self.logical_ref()[cid as usize].level == level)
            .collect();

        let mut stolen: Vec<(Distance, PointId)> = Vec::new();
        for sid in siblings {
            let s_pid = self.logical_ref()[sid as usize].point_id;
            let mut sub_pts = Vec::new();
            self.collect_subtree_points(sid, &mut sub_pts);
            let has_violation = sub_pts.iter().any(|&q| {
                q != s_pid && self.distance_ids(new_pid, q) < self.distance_ids(s_pid, q)
            });
            if !has_violation {
                continue;
            }
            // Extract all proper descendants of `sid`, keeping `sid` itself, and re-partition.
            let mut stay: Vec<(Distance, PointId)> = Vec::new();
            for q in sub_pts {
                if q == s_pid {
                    continue;
                }
                let d_new = self.distance_ids(new_pid, q);
                let d_old = self.distance_ids(s_pid, q);
                if d_new < d_old {
                    stolen.push((d_new, q));
                } else {
                    stay.push((d_old, q));
                }
            }
            self.logical_mut()[sid as usize].children.clear();
            self.logical_mut()[sid as usize].duplicates.clear();
            if !stay.is_empty() {
                self.build_subtree_into_logical(sid, level, &stay);
            }
        }
        if !stolen.is_empty() {
            self.build_subtree_into_logical(new_nid, level, &stolen);
            self.prune_unreachable_logical_nodes();
        }
    }

    fn find_duplicate_owner(&self, pid: PointId) -> Option<(usize, usize)> {
        for (i, node) in self.logical_ref().iter().enumerate() {
            if let Some(pos) = node.duplicates.iter().position(|&d| d == pid) {
                return Some((i, pos));
            }
        }
        None
    }

    fn shift_point_ids_after_removal(&mut self, removed: PointId) {
        for node in self.logical_mut() {
            if node.point_id > removed {
                node.point_id -= 1;
            }
            for d in &mut node.duplicates {
                if *d > removed {
                    *d -= 1;
                }
            }
        }
    }

    fn collect_subtree_points(&self, root: NodeId, out: &mut Vec<PointId>) {
        let log = self.logical_ref();
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            let node = &log[u as usize];
            out.push(node.point_id);
            out.extend_from_slice(&node.duplicates);
            for &c in &node.children {
                stack.push(c);
            }
        }
    }

    fn prune_unreachable_logical_nodes(&mut self) {
        let len = self.logical_ref().len();
        if len == 0 {
            return;
        }
        let mut reachable = vec![false; len];
        let mut stack = vec![0u32];
        while let Some(u) = stack.pop() {
            if reachable[u as usize] {
                continue;
            }
            reachable[u as usize] = true;
            for &c in &self.logical_ref()[u as usize].children {
                stack.push(c);
            }
        }
        if reachable.iter().all(|&r| r) {
            return;
        }
        let mut remap = vec![NULL_NODE; len];
        let mut new_logical = Vec::new();
        for (old_id, node) in self.logical_mut().drain(..).enumerate() {
            if reachable[old_id] {
                remap[old_id] = new_logical.len() as NodeId;
                new_logical.push(node);
            }
        }
        for node in &mut new_logical {
            if node.parent != NULL_NODE {
                node.parent = remap[node.parent as usize];
            }
            for c in &mut node.children {
                *c = remap[*c as usize];
            }
        }
        self.logical = Some(new_logical);
    }

    /// Compacts a [`FlatCoverGraph`] directly into flat DFS-preorder `arena`, `children_arena`,
    /// and `order` with a single reusable child buffer (zero per-node `Vec` allocations).
    fn compact_from_flat(&mut self, graph: &FlatCoverGraph) {
        self.arena.clear();
        self.children_arena.clear();
        self.order.clear();
        let n_log = graph.node_pid.len();
        self.n_logical_nodes = n_log;
        if n_log == 0 {
            return;
        }
        // Count internal nodes upfront so `arena` and `children_arena` allocate exact capacity once.
        let n_internal = graph
            .first_child
            .iter()
            .filter(|&&c| c != NULL_NODE)
            .count();
        self.arena.reserve_exact(n_log + n_internal);
        self.children_arena.reserve_exact((n_log - 1) + n_internal);
        self.order.reserve_exact(self.n_points);
        let mut child_buf = Vec::with_capacity(64);
        let _root = self.compact_flat_node(graph, 0, NULL_NODE, &mut child_buf);
    }

    fn compact_flat_node(
        &mut self,
        graph: &FlatCoverGraph,
        g_id: NodeId,
        arena_parent: NodeId,
        child_buf: &mut Vec<NodeId>,
    ) -> NodeId {
        let idx = g_id as usize;
        let point_id = graph.node_pid[idx];
        let level = graph.node_level[idx];
        let parent_dist = graph.node_parent_dist[idx];
        let arena_id = self.arena.len() as NodeId;
        let pts_begin = self.order.len() as u32;

        if graph.first_child[idx] == NULL_NODE {
            self.order.push(point_id);
            let mut d_slot = graph.first_dup[idx];
            while d_slot != NULL_NODE {
                let (dpid, nxt) = graph.dup_items[d_slot as usize];
                self.order.push(dpid);
                d_slot = nxt;
            }
            let pts_end = self.order.len() as u32;
            self.arena.push(CoverNode {
                point_id,
                level,
                parent: arena_parent,
                max_dist: 0.0,
                children_begin: 0,
                children_end: 0,
                points_begin: pts_begin,
                points_end: pts_end,
                parent_dist,
            });
            return arena_id;
        }

        self.arena.push(CoverNode {
            point_id,
            level,
            parent: arena_parent,
            max_dist: 0.0,
            children_begin: 0,
            children_end: 0,
            points_begin: pts_begin,
            points_end: pts_begin,
            parent_dist,
        });

        let self_leaf_id = self.arena.len() as NodeId;
        self.order.push(point_id);
        let mut d_slot = graph.first_dup[idx];
        while d_slot != NULL_NODE {
            let (dpid, nxt) = graph.dup_items[d_slot as usize];
            self.order.push(dpid);
            d_slot = nxt;
        }
        let self_end = self.order.len() as u32;
        self.arena.push(CoverNode {
            point_id,
            level: i32::MIN,
            parent: arena_id,
            max_dist: 0.0,
            children_begin: 0,
            children_end: 0,
            points_begin: pts_begin,
            points_end: self_end,
            parent_dist: 0.0,
        });

        let base = child_buf.len();
        let mut c = graph.first_child[idx];
        while c != NULL_NODE {
            child_buf.push(c);
            c = graph.next_sibling[c as usize];
        }
        child_buf[base..].reverse();
        let n_proper = child_buf.len() - base;
        for i in 0..n_proper {
            let gc = child_buf[base + i];
            let aid = self.compact_flat_node(graph, gc, arena_id, child_buf);
            child_buf[base + i] = aid;
        }

        let children_begin = self.children_arena.len() as u32;
        self.children_arena.push(self_leaf_id);
        self.children_arena
            .extend_from_slice(&child_buf[base..base + n_proper]);
        let children_end = self.children_arena.len() as u32;
        child_buf.truncate(base);

        let pts_end = self.order.len() as u32;
        let slot = &mut self.arena[arena_id as usize];
        slot.children_begin = children_begin;
        slot.children_end = children_end;
        slot.points_end = pts_end;
        arena_id
    }

    /// Compacts `self.logical` into flat DFS-preorder `arena`, `children_arena`, and `order`
    /// by translating into [`FlatCoverGraph`] and reusing [`Self::compact_from_flat`].
    fn compact_from_logical(&mut self) {
        let n_log = self.logical_ref().len();
        if n_log == 0 {
            self.arena.clear();
            self.children_arena.clear();
            self.order.clear();
            self.n_logical_nodes = 0;
            return;
        }
        let mut graph = FlatCoverGraph::with_capacity(n_log);
        for lid in 0..n_log {
            let (pid, lvl, parent) = {
                let ln = &self.logical_ref()[lid];
                (ln.point_id, ln.level, ln.parent)
            };
            let p_dist = if parent == NULL_NODE {
                0.0
            } else {
                let p_pid = self.logical_ref()[parent as usize].point_id;
                encode_parent_dist(self.distance_ids(p_pid, pid))
            };
            let _ = graph.push_node(pid, lvl, p_dist);
        }
        for (lid, ln) in self.logical_ref().iter().enumerate() {
            // `push_child` prepends and `compact_flat_node` reverses back to creation order.
            for &cid in &ln.children {
                graph.push_child(lid as NodeId, cid);
            }
            for &dpid in ln.duplicates.iter().rev() {
                graph.push_dup(lid as NodeId, dpid);
            }
        }
        self.compact_from_flat(&graph);
    }

    /// Computes exact tight `max_dist` bottom-up directly on the compacted DFS-preorder arena
    /// using pruned ball-tree `farthest` search (zero temporary point-list allocations).
    fn recompute_arena_max_dists(&mut self) {
        let n_arena = self.arena.len();
        if n_arena == 0 {
            return;
        }
        let mut far_stack: Vec<(NodeId, Distance)> = Vec::with_capacity(64);
        // Because `compact_from_logical` emits nodes in DFS preorder, reverse index order is postorder.
        for aid in (0..n_arena).rev() {
            let u = self.arena[aid];
            if u.is_leaf() {
                self.arena[aid].max_dist = 0.0;
                continue;
            }
            let center = u.point_id;
            let mut md = 0.0_f64;
            far_stack.clear();
            // Skip child 0 (explicit self-leaf at distance 0 from `center`).
            for cpos in (u.children_begin as usize + 1)..(u.children_end as usize) {
                let cid = self.children_arena[cpos];
                let d_c = self.distance_ids(center, self.arena[cid as usize].point_id);
                if d_c > md {
                    md = d_c;
                }
                if !self.arena[cid as usize].is_leaf()
                    && d_c + self.arena[cid as usize].max_dist > md
                {
                    far_stack.push((cid, d_c));
                }
            }
            while let Some((wid, dw)) = far_stack.pop() {
                let w = self.arena[wid as usize];
                if dw + w.max_dist <= md {
                    continue;
                }
                for cpos in (w.children_begin as usize + 1)..(w.children_end as usize) {
                    let cid = self.children_arena[cpos];
                    let cn = self.arena[cid as usize];
                    let d_c = self.distance_ids(center, cn.point_id);
                    if d_c > md {
                        md = d_c;
                    }
                    if !cn.is_leaf() && d_c + cn.max_dist > md {
                        far_stack.push((cid, d_c));
                    }
                }
            }
            self.arena[aid].max_dist = md;
        }
    }

    #[inline]
    fn insert_node_self_points(&self, node: CoverNode, dist: Distance, sink: &mut TopKSink) {
        if node.is_leaf() {
            for &pid in &self.order[node.points_begin as usize..node.points_end as usize] {
                sink.push(dist, pid);
            }
        } else {
            let self_leaf = self.arena[self.children_arena[node.children_begin as usize] as usize];
            for &pid in &self.order[self_leaf.points_begin as usize..self_leaf.points_end as usize]
            {
                sink.push(dist, pid);
            }
        }
    }

    fn knn_single(
        &self,
        query: &[f64],
        p_query: &PreparedQuery,
        approx: Distance,
        sink: &mut TopKSink,
        pq: &mut BinaryHeap<MinNodeEntry>,
    ) {
        sink.reset();
        pq.clear();
        let root = self.arena[0];
        let d_root = self.distance_to_prepared_query(root.point_id, query, p_query);
        self.insert_node_self_points(root, d_root, sink);
        if !root.is_leaf() {
            let lb = (d_root - root.max_dist).max(0.0);
            if lb * approx <= sink.bound() {
                pq.push(MinNodeEntry {
                    lb,
                    center_dist: d_root,
                    node: 0,
                });
            }
        }

        let inv_approx = 1.0 / approx;
        let use_parent_prune = !matches!(self.metric, CoverMetric::Euclidean) || self.dim >= 8;
        while let Some(cand) = pq.pop() {
            let mut bound = sink.bound();
            if cand.lb * approx > bound {
                break;
            }
            let node = self.arena[cand.node as usize];
            let d_qp = cand.center_dist;
            let mut bound_scaled = bound * inv_approx;
            // Child 0 is the explicit self-leaf already scored when its parent was evaluated.
            for &cid in
                &self.children_arena[node.children_begin as usize + 1..node.children_end as usize]
            {
                let child = self.arena[cid as usize];
                // Two-sided M-tree / Curtin triangle-inequality filter using cached `parent_dist`
                // skips evaluating `d(q, child)` for expensive or high-dim metrics whenever
                // `|d(q, p) - d(p, c)| - max_dist(c)` already exceeds the current k-NN bound.
                if use_parent_prune
                    && parent_dist_lower_bound(d_qp, child.parent_dist, child.max_dist)
                        > bound_scaled
                {
                    continue;
                }
                let d_c = self.distance_to_prepared_query(child.point_id, query, p_query);
                if d_c <= bound {
                    self.insert_node_self_points(child, d_c, sink);
                    bound = sink.bound();
                    bound_scaled = bound * inv_approx;
                }
                if !child.is_leaf() {
                    let lb = (d_c - child.max_dist).max(0.0);
                    if lb <= bound_scaled {
                        pq.push(MinNodeEntry {
                            lb,
                            center_dist: d_c,
                            node: cid,
                        });
                    }
                }
            }
        }
    }

    fn count_radius_single(
        &self,
        query: &[f64],
        p_query: &PreparedQuery,
        radius: Distance,
        stack: &mut Vec<(NodeId, Distance)>,
    ) -> usize {
        stack.clear();
        let d_root = self.distance_to_prepared_query(self.arena[0].point_id, query, p_query);
        stack.push((0, d_root));
        let mut count = 0usize;

        while let Some((nid, d_center)) = stack.pop() {
            let node = self.arena[nid as usize];
            if d_center - node.max_dist > radius {
                continue;
            }
            if node.is_leaf() {
                if d_center <= radius {
                    count += (node.points_end - node.points_begin) as usize;
                }
                continue;
            }
            if d_center + node.max_dist <= radius {
                count += (node.points_end - node.points_begin) as usize;
                continue;
            }
            let self_leaf = self.arena[self.children_arena[node.children_begin as usize] as usize];
            if d_center <= radius {
                count += (self_leaf.points_end - self_leaf.points_begin) as usize;
            }
            for &cid in
                &self.children_arena[node.children_begin as usize + 1..node.children_end as usize]
            {
                let child = self.arena[cid as usize];
                if parent_dist_lower_bound(d_center, child.parent_dist, child.max_dist) > radius {
                    continue;
                }
                if parent_dist_upper_bound(d_center, child.parent_dist, child.max_dist) <= radius {
                    count += (child.points_end - child.points_begin) as usize;
                    continue;
                }
                let d_c = self.distance_to_prepared_query(child.point_id, query, p_query);
                if d_c - child.max_dist <= radius {
                    if child.is_leaf() {
                        count += (child.points_end - child.points_begin) as usize;
                    } else {
                        stack.push((cid, d_c));
                    }
                }
            }
        }
        count
    }

    fn radius_single(
        &self,
        query: &[f64],
        p_query: &PreparedQuery,
        radius: Distance,
        stack: &mut Vec<(NodeId, Distance)>,
        hits: &mut Vec<(Distance, PointId)>,
    ) {
        stack.clear();
        let d_root = self.distance_to_prepared_query(self.arena[0].point_id, query, p_query);
        stack.push((0, d_root));

        while let Some((nid, d_center)) = stack.pop() {
            let node = self.arena[nid as usize];
            if d_center - node.max_dist > radius {
                continue;
            }
            if node.is_leaf() {
                if d_center <= radius {
                    for &pid in &self.order[node.points_begin as usize..node.points_end as usize] {
                        hits.push((d_center, pid));
                    }
                }
                continue;
            }
            if d_center + node.max_dist <= radius {
                for &pid in &self.order[node.points_begin as usize..node.points_end as usize] {
                    hits.push((self.distance_to_prepared_query(pid, query, p_query), pid));
                }
                continue;
            }
            let self_leaf = self.arena[self.children_arena[node.children_begin as usize] as usize];
            if d_center <= radius {
                for &pid in
                    &self.order[self_leaf.points_begin as usize..self_leaf.points_end as usize]
                {
                    hits.push((d_center, pid));
                }
            }
            for &cid in
                &self.children_arena[node.children_begin as usize + 1..node.children_end as usize]
            {
                let child = self.arena[cid as usize];
                if parent_dist_lower_bound(d_center, child.parent_dist, child.max_dist) > radius {
                    continue;
                }
                let d_c = self.distance_to_prepared_query(child.point_id, query, p_query);
                if d_c - child.max_dist <= radius {
                    if child.is_leaf() {
                        for &pid in
                            &self.order[child.points_begin as usize..child.points_end as usize]
                        {
                            hits.push((d_c, pid));
                        }
                    } else {
                        stack.push((cid, d_c));
                    }
                }
            }
        }
    }
}

impl MetricTree for CoverTree {
    #[inline]
    fn root(&self) -> NodeId {
        if self.arena.is_empty() { NULL_NODE } else { 0 }
    }

    #[inline]
    fn parent(&self, node: NodeId) -> NodeId {
        self.arena[node as usize].parent
    }

    #[inline]
    fn num_points(&self) -> usize {
        self.n_points
    }

    #[inline]
    fn num_nodes(&self) -> usize {
        self.arena.len()
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn is_leaf(&self, node: NodeId) -> bool {
        self.arena[node as usize].is_leaf()
    }

    #[inline]
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        let n = self.arena[node as usize];
        out.extend_from_slice(
            &self.children_arena[n.children_begin as usize..n.children_end as usize],
        );
    }

    #[inline]
    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = self.arena[node as usize];
        &self.order[n.points_begin as usize..n.points_end as usize]
    }

    #[inline]
    fn num_descendants(&self, node: NodeId) -> usize {
        let n = self.arena[node as usize];
        (n.points_end - n.points_begin) as usize
    }

    #[inline]
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.arena[node as usize].max_dist
    }

    #[inline]
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        if std::ptr::eq(self, other) {
            return self.distance_ids(self_pt, other_pt);
        }
        if self.prepared.is_active() && other.prepared.is_active() {
            return self.prepared.dist_pair(self_pt, &other.prepared, other_pt);
        }
        self.metric
            .coord_distance(self.coord_slice(self_pt), other.coord_slice(other_pt))
    }

    #[inline]
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let a = self.arena[self_node as usize];
        let b = other.arena[other_node as usize];
        let d_center = self.point_distance(a.point_id, other, b.point_id);
        (d_center - a.max_dist - b.max_dist).max(0.0)
    }

    #[inline]
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let a = self.arena[self_node as usize];
        let b = other.arena[other_node as usize];
        let d_center = self.point_distance(a.point_id, other, b.point_id);
        d_center + a.max_dist + b.max_dist
    }

    #[inline]
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        let n = self.arena[node as usize];
        (self.distance_to_point(n.point_id, point) - n.max_dist).max(0.0)
    }
}

/// Flat intrusive cover-tree representation used during bulk construction (zero per-node `Vec`s).
struct FlatCoverGraph {
    node_pid: Vec<PointId>,
    node_level: Vec<i32>,
    node_parent_dist: Vec<f32>,
    first_child: Vec<NodeId>,
    next_sibling: Vec<NodeId>,
    first_dup: Vec<u32>,
    /// Intrusive duplicate pool `(point_id, next_slot)` — empty when there are no duplicates.
    dup_items: Vec<(PointId, u32)>,
}

impl FlatCoverGraph {
    fn with_capacity(cap: usize) -> Self {
        Self {
            node_pid: Vec::with_capacity(cap),
            node_level: Vec::with_capacity(cap),
            node_parent_dist: Vec::with_capacity(cap),
            first_child: Vec::with_capacity(cap),
            next_sibling: Vec::with_capacity(cap),
            first_dup: Vec::with_capacity(cap),
            dup_items: Vec::new(),
        }
    }

    #[inline]
    fn push_node(&mut self, pid: PointId, level: i32, parent_dist: f32) -> NodeId {
        let id = self.node_pid.len() as NodeId;
        self.node_pid.push(pid);
        self.node_level.push(level);
        self.node_parent_dist.push(parent_dist);
        self.first_child.push(NULL_NODE);
        self.next_sibling.push(NULL_NODE);
        self.first_dup.push(NULL_NODE);
        id
    }

    #[inline]
    fn push_child(&mut self, parent: NodeId, child: NodeId) {
        self.next_sibling[child as usize] = self.first_child[parent as usize];
        self.first_child[parent as usize] = child;
    }

    #[inline]
    fn push_dup(&mut self, node: NodeId, pid: PointId) {
        let slot = self.dup_items.len() as u32;
        self.dup_items.push((pid, self.first_dup[node as usize]));
        self.first_dup[node as usize] = slot;
    }
}

/// Reusable partitioning scratch buffers shared across all levels of bulk cover-tree build.
struct FlatBuildScratch {
    candidates: Vec<(Distance, PointId)>,
    scratch: Vec<(Distance, PointId)>,
    lm_pids: Vec<PointId>,
    lm_nodes: Vec<NodeId>,
    lm_d_center: Vec<Distance>,
    non_lm: Vec<(PointId, Distance, u32, Distance, u32)>,
    bucket_counts: Vec<usize>,
    bucket_offsets: Vec<usize>,
    task_stack: Vec<(NodeId, usize, usize)>,
}

impl FlatBuildScratch {
    fn with_capacity(n_cands: usize) -> Self {
        Self {
            candidates: Vec::with_capacity(n_cands),
            scratch: vec![(0.0, 0); n_cands],
            lm_pids: Vec::with_capacity(32),
            lm_nodes: Vec::with_capacity(32),
            lm_d_center: Vec::with_capacity(32),
            non_lm: Vec::with_capacity(n_cands.min(4096)),
            bucket_counts: Vec::with_capacity(32),
            bucket_offsets: Vec::with_capacity(33),
            task_stack: Vec::with_capacity(64),
        }
    }
}

fn validate_base(base: f64) -> Result<(), TreeError> {
    if !base.is_finite() || base <= 1.0 {
        return Err(TreeError::InvalidParameter(err_msg!(
            "CoverTree base must be finite and strictly greater than 1.0",
            "CoverTree base must be finite and strictly greater than 1.0, got {base}"
        )));
    }
    Ok(())
}

#[cfg(feature = "ndarray")]
fn collect_rows(view: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    Ok(crate::types::borrow_array_view(view)?.into_owned())
}

#[cfg(test)]
mod size_tests {
    use super::CoverNode;

    #[test]
    fn cover_node_is_40_bytes() {
        assert_eq!(std::mem::size_of::<CoverNode>(), 40);
    }
}
