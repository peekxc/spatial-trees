//! Arena-allocated Callahan–Kosaraju fair split tree built in worst-case $O(d n \log n)$ time.
//!
//! Each internal node bisects the longest side of its point set's tight axis-aligned bounding
//! box at the midpoint. Using a hybrid introsplit builder — in-place top-down fair splitting with
//! an automatic fallback to Callahan & Kosaraju's (JACM 1995) partial split trees over
//! doubly-linked sorted coordinate lists when consecutive unbalanced splits occur — construction
//! runs in $O(d n \log n)$ worst-case time even on exponentially skewed or clustered inputs while
//! using $O(1)$ auxiliary heap on typical inputs, storing compact 32-byte nodes, tight split-axis
//! child bounds for $O(1)$ incremental single-tree queries, and lazy bottom-up per-node AABBs /
//! enclosing radii for WSPD and dual-tree traversals.

use std::sync::OnceLock;

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

use crate::bounds::{AabbView, point_interval_min_gap};
use crate::inspect::SplitTreeStructure;
use crate::knn_sink::TopKSink;
use crate::metrics::{LpMetric, Metric, euclid_dist_sq_unrolled};
use crate::parallel::{build_csr_with_scratch, fill_knn_with_scratch, map_with_scratch};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, FlatMatrix, KnnResult, NULL_NODE, NodeId, PointId, TreeError,
    ensure_all_finite, ensure_u32_capacity, err_msg,
};
use crate::veb::{TreeLayout, compact_binary_arena};

/// Subset size below which direct in-place fair splitting avoids doubly-linked list overhead.
const SMALL_DIRECT_CUTOFF: usize = 64;

/// Maximum consecutive heavily unbalanced splits (`max_child > 7/8 * m`) allowed before falling
/// back on that subtree to the Callahan–Kosaraju partial-split-tree builder.
const INTRO_BAD_STREAK_LIMIT: u32 = 4;

/// Compact 32-byte node stored contiguously inside a [`SplitTree`] arena (2 nodes per cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitNode {
    /// Tight maximum coordinate of the left child along `split_dim` (`NaN` for leaves).
    pub left_max: f64,
    /// Tight minimum coordinate of the right child along `split_dim` (`NaN` for leaves).
    pub right_min: f64,
    /// Left child node ID (internal) or start offset into the tree-ordered point arrays (leaf).
    pub left_or_begin: u32,
    /// Right child node ID (internal) or exclusive end offset into the tree-ordered arrays (leaf).
    pub right_or_end: u32,
    /// Coordinate axis bisected by this split (`u32::MAX` for leaves).
    pub split_dim: u32,
    /// Number of points contained in this subtree.
    pub count: u32,
}

impl SplitNode {
    /// Returns `true` when this node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.split_dim == u32::MAX
    }

    /// Returns the left child node ID, or [`NULL_NODE`] for leaves.
    #[inline]
    #[must_use]
    pub fn left(&self) -> NodeId {
        if self.is_leaf() {
            NULL_NODE
        } else {
            self.left_or_begin
        }
    }

    /// Returns the right child node ID, or [`NULL_NODE`] for leaves.
    #[inline]
    #[must_use]
    pub fn right(&self) -> NodeId {
        if self.is_leaf() {
            NULL_NODE
        } else {
            self.right_or_end
        }
    }
}

/// Lazy bottom-up per-node geometry and parent/point-range maps materialized on demand for WSPD,
/// dual-tree traversals, and structural inspection.
#[derive(Debug, Clone)]
struct SplitGeomAux {
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
    max_side: Vec<f64>,
    enclosing_radius: Vec<Distance>,
    depth: Vec<u32>,
    parent: Vec<NodeId>,
    points_begin: Vec<u32>,
    inv_order: Vec<PointId>,
}

/// Callahan–Kosaraju fair split tree supporting exact proximity queries, dual-tree traversals,
/// and linear-size Well-Separated Pair Decompositions (WSPDs).
#[derive(Debug)]
pub struct SplitTree<M: Metric = LpMetric> {
    metric: M,
    layout: TreeLayout,
    n_points: usize,
    dim: usize,
    height: u32,
    nodes: Vec<SplitNode>,
    root_min: Vec<f64>,
    root_max: Vec<f64>,
    /// Lazy bottom-up AABBs, `max_side`, `enclosing_radius`, `depth`, `parent`, `points_begin`,
    /// and `inv_order` for WSPD / dual-tree / inspection.
    geom_aux: OnceLock<SplitGeomAux>,
    /// Maps tree position `pos` -> caller point ID.
    order: Vec<PointId>,
    /// Flat row-major `(n_points, dim)` coordinates stored in contiguous tree order.
    coords: Vec<f64>,
}

impl<M: Metric> Clone for SplitTree<M> {
    fn clone(&self) -> Self {
        Self {
            metric: self.metric.clone(),
            layout: self.layout,
            n_points: self.n_points,
            dim: self.dim,
            height: self.height,
            nodes: self.nodes.clone(),
            root_min: self.root_min.clone(),
            root_max: self.root_max.clone(),
            geom_aux: OnceLock::new(),
            order: self.order.clone(),
            coords: self.coords.clone(),
        }
    }
}

impl<M: Metric> SplitTree<M> {
    /// Builds a fair split tree from row-major `points` of shape `(n_points, dim)`.
    ///
    /// # Errors
    /// Returns [`TreeError`] if `metric` does not support AABB bounds, `dim == 0`,
    /// `points` contains non-finite values, or `n_points` exceeds `u32` capacity.
    #[cfg(feature = "ndarray")]
    pub fn build(points: ArrayView2<'_, f64>, metric: M) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        let raw_coords = crate::types::borrow_array_view(points)?;
        Self::build_validated(&raw_coords, n_points, dim, metric)
    }

    /// Builds a fair split tree from a flat row-major [`FlatMatrix`] without `ndarray`.
    pub fn build_flat(points: FlatMatrix<'_>, metric: M) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        ensure_all_finite(points.as_slice(), "points")?;
        Self::build_validated(points.as_slice(), n_points, dim, metric)
    }

    fn build_validated(
        raw_coords: &[f64],
        n_points: usize,
        dim: usize,
        metric: M,
    ) -> Result<Self, TreeError> {
        if !metric.supports_aabb() {
            return Err(TreeError::UnsupportedMetric(format!(
                "SplitTree requires an AABB-compatible Lp metric, got '{}'",
                metric.name()
            )));
        }
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;
        if n_points == 0 {
            return Ok(Self::empty(metric, dim));
        }
        if n_points == 1 {
            let pt = raw_coords[0..dim].to_vec();
            return Ok(Self {
                metric,
                layout: TreeLayout::Dfs,
                n_points: 1,
                dim,
                height: 0,
                nodes: vec![SplitNode {
                    left_max: f64::NAN,
                    right_min: f64::NAN,
                    left_or_begin: 0,
                    right_or_end: 1,
                    split_dim: u32::MAX,
                    count: 1,
                }],
                root_min: pt.clone(),
                root_max: pt.clone(),
                geom_aux: OnceLock::new(),
                order: vec![0],
                coords: pt,
            });
        }

        let mut builder = IntroSplitBuilder::new(raw_coords, n_points, dim);
        builder.build_root();
        Ok(builder.finish(metric))
    }

    fn empty(metric: M, dim: usize) -> Self {
        Self {
            metric,
            layout: TreeLayout::Dfs,
            n_points: 0,
            dim,
            height: 0,
            nodes: Vec::new(),
            root_min: Vec::new(),
            root_max: Vec::new(),
            geom_aux: OnceLock::new(),
            order: Vec::new(),
            coords: Vec::new(),
        }
    }

    /// Returns lazily-computed per-node AABBs, `max_side`, `enclosing_radius`, `depth`, `parent`,
    /// `points_begin`, and `inv_order`.
    #[inline]
    fn geom_aux(&self) -> &SplitGeomAux {
        if let Some(aux) = self.geom_aux.get() {
            return aux;
        }
        self.init_geom_aux()
    }

    #[cold]
    #[inline(never)]
    fn init_geom_aux(&self) -> &SplitGeomAux {
        self.geom_aux.get_or_init(|| self.compute_geom_aux())
    }

    /// Computes exact tight AABBs, `max_side`, `enclosing_radius`, `depth`, `parent`,
    /// `points_begin`, and `inv_order` bottom-up in O(d n).
    fn compute_geom_aux(&self) -> SplitGeomAux {
        let n_nodes = self.nodes.len();
        let d = self.dim;
        if n_nodes == 0 {
            return SplitGeomAux {
                aabb_mins: Vec::new(),
                aabb_maxs: Vec::new(),
                max_side: Vec::new(),
                enclosing_radius: Vec::new(),
                depth: Vec::new(),
                parent: Vec::new(),
                points_begin: Vec::new(),
                inv_order: Vec::new(),
            };
        }

        // Compute layout-independent postorder, parents, and depths in one O(n) pass.
        let mut depth = vec![0u32; n_nodes];
        let mut parent = vec![NULL_NODE; n_nodes];
        let mut postorder = Vec::with_capacity(n_nodes);
        let mut stack = Vec::with_capacity(n_nodes.min(128));
        stack.push(0u32);
        while let Some(u) = stack.pop() {
            postorder.push(u);
            let node = self.nodes[u as usize];
            if !node.is_leaf() {
                let l = node.left_or_begin;
                let r = node.right_or_end;
                let nd = depth[u as usize] + 1;
                depth[l as usize] = nd;
                depth[r as usize] = nd;
                parent[l as usize] = u;
                parent[r as usize] = u;
                stack.push(l);
                stack.push(r);
            }
        }
        postorder.reverse();

        let mut aabb_mins = vec![f64::INFINITY; n_nodes * d];
        let mut aabb_maxs = vec![f64::NEG_INFINITY; n_nodes * d];
        let mut max_side = vec![0.0_f64; n_nodes];
        let mut enclosing_radius = vec![0.0_f64; n_nodes];
        let mut points_begin = vec![0u32; n_nodes];

        for &nid_u32 in &postorder {
            let nid = nid_u32 as usize;
            let node = self.nodes[nid];
            let base = nid * d;
            if node.is_leaf() {
                points_begin[nid] = node.left_or_begin;
                for pos in node.left_or_begin as usize..node.right_or_end as usize {
                    let pt = &self.coords[pos * d..(pos + 1) * d];
                    for j in 0..d {
                        aabb_mins[base + j] = aabb_mins[base + j].min(pt[j]);
                        aabb_maxs[base + j] = aabb_maxs[base + j].max(pt[j]);
                    }
                }
            } else {
                let l = node.left_or_begin as usize;
                let r = node.right_or_end as usize;
                points_begin[nid] = points_begin[l];
                let lb = l * d;
                let rb = r * d;
                for j in 0..d {
                    aabb_mins[base + j] = aabb_mins[lb + j].min(aabb_mins[rb + j]);
                    aabb_maxs[base + j] = aabb_maxs[lb + j].max(aabb_maxs[rb + j]);
                }
            }
            let mut ms = 0.0_f64;
            for j in 0..d {
                let side = aabb_maxs[base + j] - aabb_mins[base + j];
                if side > ms {
                    ms = side;
                }
            }
            max_side[nid] = ms;
            // Enclosing ball radius around each node's bounding-box center: half the box diagonal
            // 0.5 * d(aabb_min, aabb_max), matching the exact Callahan–Kosaraju enclosing ball of R(u).
            enclosing_radius[nid] = 0.5
                * self
                    .metric
                    .distance(&aabb_mins[base..base + d], &aabb_maxs[base..base + d]);
        }

        let mut inv_order = vec![0u32; self.n_points];
        for (pos, &pid) in self.order.iter().enumerate() {
            inv_order[pid as usize] = pos as PointId;
        }

        SplitGeomAux {
            aabb_mins,
            aabb_maxs,
            max_side,
            enclosing_radius,
            depth,
            parent,
            points_begin,
            inv_order,
        }
    }

    /// Returns a reference to the tree's metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> &M {
        &self.metric
    }

    /// Returns the maximum depth of the tree (0 when empty or containing a single node).
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the current arena memory layout (`Dfs`, `Bfs`, or `Veb`).
    #[inline]
    #[must_use]
    pub fn layout(&self) -> TreeLayout {
        self.layout
    }

    /// Returns the root axis-aligned bounding box `(min, max)` slices, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Option<(&[f64], &[f64])> {
        if self.nodes.is_empty() {
            None
        } else {
            Some((&self.root_min, &self.root_max))
        }
    }

    /// Returns the enclosing ball radius $\rho_{\text{root}}$ of the root node (0.0 when empty).
    #[inline]
    #[must_use]
    pub fn root_radius(&self) -> Distance {
        if self.nodes.is_empty() {
            0.0
        } else {
            0.5 * self.metric.distance(&self.root_min, &self.root_max)
        }
    }

    /// Returns the tight enclosing ball radius $\rho_u = \max_{p \in S_u} d(p, c_u)$ of `node`.
    #[inline]
    #[must_use]
    pub fn enclosing_radius(&self, node: NodeId) -> Distance {
        self.geom_aux().enclosing_radius[node as usize]
    }

    /// Returns the metric distance between the bounding-box centers of nodes `u` and `v`.
    #[inline]
    #[must_use]
    pub fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let a = self.node_aabb(u);
        let b = self.node_aabb(v);
        let d = self.dim;
        if d <= 32 {
            let mut ca = [0.0_f64; 32];
            let mut cb = [0.0_f64; 32];
            for j in 0..d {
                ca[j] = 0.5 * (a.min[j] + a.max[j]);
                cb[j] = 0.5 * (b.min[j] + b.max[j]);
            }
            self.metric.distance(&ca[..d], &cb[..d])
        } else {
            let ca: Vec<f64> = (0..d).map(|j| 0.5 * (a.min[j] + a.max[j])).collect();
            let cb: Vec<f64> = (0..d).map(|j| 0.5 * (b.min[j] + b.max[j])).collect();
            self.metric.distance(&ca, &cb)
        }
    }

    /// Returns the longest bounding-box side length $L_{\max}(R(u))$ of `node`.
    #[inline]
    #[must_use]
    pub fn max_side(&self, node: NodeId) -> f64 {
        self.geom_aux().max_side[node as usize]
    }

    /// Returns the flat node arena slice.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[SplitNode] {
        &self.nodes
    }

    /// Returns the tight axis-aligned bounding box of `node`.
    #[inline]
    #[must_use]
    pub fn node_aabb(&self, node: NodeId) -> AabbView<'_> {
        let aux = self.geom_aux();
        let start = node as usize * self.dim;
        AabbView::new(
            &aux.aabb_mins[start..start + self.dim],
            &aux.aabb_maxs[start..start + self.dim],
        )
    }

    /// Returns the coordinate slice of the point at tree position `pos`.
    #[inline]
    #[must_use]
    pub fn coord_at_pos(&self, pos: usize) -> &[f64] {
        let start = pos * self.dim;
        &self.coords[start..start + self.dim]
    }

    /// Returns the coordinate slice of caller point `point_id`.
    #[inline]
    #[must_use]
    pub fn coord_of_point(&self, point_id: PointId) -> &[f64] {
        let pos = self.geom_aux().inv_order[point_id as usize] as usize;
        self.coord_at_pos(pos)
    }

    /// Returns a canonical representative point ID for `node` without branching on leaf status.
    #[inline]
    #[must_use]
    pub(crate) fn representative_point(&self, node: NodeId) -> PointId {
        let pos = self.geom_aux().points_begin[node as usize] as usize;
        self.order[pos]
    }

    /// Returns `(rep(u), rep(v), d(rep(u), rep(v)))` directly from tree-ordered coordinates,
    /// avoiding `inv_order` indirection in WSPD pair loops.
    #[inline]
    #[must_use]
    pub(crate) fn representative_pair_distance(
        &self,
        u: NodeId,
        v: NodeId,
    ) -> (PointId, PointId, Distance) {
        let aux = self.geom_aux();
        let pos_u = aux.points_begin[u as usize] as usize;
        let pos_v = aux.points_begin[v as usize] as usize;
        let pu = self.order[pos_u];
        let pv = self.order[pos_v];
        let dist = self
            .metric
            .distance(self.coord_at_pos(pos_u), self.coord_at_pos(pos_v));
        (pu, pv, dist)
    }

    /// Materializes indexed coordinates in flat row-major caller order `(n_points, dim)`.
    #[must_use]
    pub fn points_in_caller_order(&self) -> Vec<f64> {
        let mut points = vec![0.0_f64; self.n_points * self.dim];
        for (pos, &caller_id) in self.order.iter().enumerate() {
            let dst = caller_id as usize * self.dim;
            let src = pos * self.dim;
            points[dst..dst + self.dim].copy_from_slice(&self.coords[src..src + self.dim]);
        }
        points
    }

    /// Reorders the node arena in-place into `layout` (`Dfs`, `Bfs`, or `Veb`) in $O(n)$ time.
    pub fn compact(&mut self, layout: TreeLayout) {
        self.layout = layout;
        if self.nodes.len() <= 1 {
            return;
        }
        compact_binary_arena(
            &mut self.nodes,
            layout,
            |node| {
                if node.is_leaf() {
                    (NULL_NODE, NULL_NODE)
                } else {
                    (node.left_or_begin, node.right_or_end)
                }
            },
            |node, old_to_new| {
                if !node.is_leaf() {
                    node.left_or_begin = old_to_new[node.left_or_begin as usize];
                    node.right_or_end = old_to_new[node.right_or_end as usize];
                }
            },
        );
        self.geom_aux = OnceLock::new();
    }

    /// Verifies structural and fair-split geometric invariants on every node of this tree.
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        let aux = self.geom_aux();
        let mut center = vec![0.0_f64; self.dim];
        for (idx, node) in self.nodes.iter().enumerate() {
            let aabb = self.node_aabb(idx as NodeId);
            let mut max_side = 0.0_f64;
            for d in 0..self.dim {
                if aabb.min[d] > aabb.max[d] {
                    return Err(TreeError::InvalidParameter(format!(
                        "node {idx} has inverted AABB on dim {d}"
                    )));
                }
                let side = aabb.max[d] - aabb.min[d];
                if side > max_side {
                    max_side = side;
                }
                center[d] = 0.5 * (aabb.min[d] + aabb.max[d]);
            }
            if (aux.max_side[idx] - max_side).abs() > 1e-10 * (1.0 + max_side) {
                return Err(TreeError::InvalidParameter(format!(
                    "node {idx} max_side mismatch: {} vs {max_side}",
                    aux.max_side[idx]
                )));
            }
            let pb = aux.points_begin[idx] as usize;
            let pe = pb + node.count as usize;
            let mut max_r = 0.0_f64;
            for pos in pb..pe {
                let pt = self.coord_at_pos(pos);
                for d in 0..self.dim {
                    if pt[d] < aabb.min[d] - 1e-12 || pt[d] > aabb.max[d] + 1e-12 {
                        return Err(TreeError::InvalidParameter(format!(
                            "point outside AABB at node {idx}"
                        )));
                    }
                }
                let dist = self.metric.distance(&center, pt);
                if dist > max_r {
                    max_r = dist;
                }
            }
            if aux.enclosing_radius[idx] + 1e-10 < max_r {
                return Err(TreeError::InvalidParameter(format!(
                    "node {idx} enclosing_radius {} < max point dist {max_r}",
                    aux.enclosing_radius[idx]
                )));
            }
            if !node.is_leaf() {
                let l_idx = node.left_or_begin as usize;
                let r_idx = node.right_or_end as usize;
                let l_begin = aux.points_begin[l_idx];
                let l_end = l_begin + self.nodes[l_idx].count;
                let r_begin = aux.points_begin[r_idx];
                let r_end = r_begin + self.nodes[r_idx].count;
                if l_begin != aux.points_begin[idx]
                    || l_end != r_begin
                    || r_end != aux.points_begin[idx] + node.count
                {
                    return Err(TreeError::InvalidParameter(format!(
                        "node {idx} child point ranges are not contiguous"
                    )));
                }
                let sd = node.split_dim as usize;
                let sd_len = aabb.max[sd] - aabb.min[sd];
                if sd_len + 1e-10 * (1.0 + max_side) < max_side {
                    return Err(TreeError::InvalidParameter(format!(
                        "node {idx} split_dim {sd} is not longest axis"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Exports a read-only structural snapshot for visualization and inspection.
    #[must_use]
    pub fn structure(&self) -> SplitTreeStructure {
        let aux = self.geom_aux();
        let n_nodes = self.nodes.len();
        let mut left = Vec::with_capacity(n_nodes);
        let mut right = Vec::with_capacity(n_nodes);
        let mut counts = Vec::with_capacity(n_nodes);
        let mut split_dim = Vec::with_capacity(n_nodes);
        let mut split_val = Vec::with_capacity(n_nodes);
        for (idx, node) in self.nodes.iter().enumerate() {
            left.push(node.left());
            right.push(node.right());
            counts.push(node.count);
            split_dim.push(node.split_dim);
            if node.is_leaf() {
                split_val.push(f64::NAN);
            } else {
                let sd = node.split_dim as usize;
                let base = idx * self.dim;
                split_val.push(0.5 * (aux.aabb_mins[base + sd] + aux.aabb_maxs[base + sd]));
            }
        }
        SplitTreeStructure {
            n_points: self.n_points,
            dim: self.dim,
            n_nodes,
            height: self.height,
            left,
            right,
            parent: aux.parent.clone(),
            depth: aux.depth.clone(),
            counts,
            split_dim,
            split_val,
            max_side: aux.max_side.clone(),
            radii: aux.enclosing_radius.clone(),
            aabb_mins: aux.aabb_mins.clone(),
            aabb_maxs: aux.aabb_maxs.clone(),
            points: self.points_in_caller_order(),
        }
    }

    /// Exact single-tree $k$-nearest neighbors for a batch of `queries`.
    #[cfg(feature = "ndarray")]
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        self.query_knn_approx(queries, k, 0.0)
    }

    /// Exact or $(1 + \varepsilon)$-approximate single-tree $k$-NN for a batch of `queries`
    /// using Arya–Mount $O(1)$ incremental bounds (never allocates per-node AABBs).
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

    /// Exact or $(1 + \varepsilon)$-approximate single-tree $k$-NN over a [`FlatMatrix`].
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

    #[inline(always)]
    fn init_root_gaps(&self, q: &[f64], gaps: &mut [f64]) {
        for j in 0..self.dim {
            gaps[j] = point_interval_min_gap(q[j], self.root_min[j], self.root_max[j]);
        }
    }

    #[inline(always)]
    fn knn_cutoff_raw(
        &self,
        worst_raw: Distance,
        eps: Distance,
        inv_one_plus_eps: Distance,
    ) -> Distance {
        if !worst_raw.is_finite() {
            f64::INFINITY
        } else if eps == 0.0 {
            worst_raw
        } else {
            self.metric
                .raw_from_distance(self.metric.finalize_distance(worst_raw) * inv_one_plus_eps)
        }
    }

    #[inline(always)]
    fn advance_child_lb(
        &self,
        q: &[f64],
        cid: NodeId,
        raw_lb: Distance,
        cgap: Distance,
        old_gap: Distance,
    ) -> Distance {
        if cgap > old_gap {
            self.metric
                .advance_aabb_raw(raw_lb, cgap, old_gap)
                .unwrap_or_else(|| self.metric.min_raw_point_aabb(q, self.node_aabb(cid)))
        } else {
            raw_lb
        }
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
                "eps must be finite and non-negative",
                "eps must be finite and non-negative, got {eps}"
            )));
        }
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(num_queries, k_eff));
        }

        let inv_one_plus_eps = 1.0 / (1.0 + eps);
        let d = self.dim;
        let stack_cap = (self.height as usize * 3 + 16).min(1024);
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let is_euclid = matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean));
        let (indices, distances) = fill_knn_with_scratch(
            num_queries,
            k_eff,
            || {
                (
                    TopKSink::new(k_eff),
                    Vec::<IncStep>::with_capacity(stack_cap),
                    vec![0.0_f64; d],
                )
            },
            |(sink, stack, gaps), qi, idx_row, dist_row| {
                let q = &q_coords[qi * d..(qi + 1) * d];
                sink.reset();
                stack.clear();
                self.init_root_gaps(q, gaps);
                let root_raw = self.metric.min_raw_point_aabb(q, root_aabb);
                stack.push(IncStep::Visit {
                    nid: 0,
                    raw_lb: root_raw,
                });

                while let Some(step) = stack.pop() {
                    let (nid, raw_lb) = match step {
                        IncStep::Restore { dim, old_gap } => {
                            gaps[dim as usize] = old_gap;
                            continue;
                        }
                        IncStep::Visit { nid, raw_lb } => (nid, raw_lb),
                        IncStep::SetAndVisit {
                            nid,
                            raw_lb,
                            dim,
                            new_gap,
                            old_gap,
                        } => {
                            if raw_lb > self.knn_cutoff_raw(sink.bound(), eps, inv_one_plus_eps) {
                                continue;
                            }
                            gaps[dim as usize] = new_gap;
                            stack.push(IncStep::Restore { dim, old_gap });
                            (nid, raw_lb)
                        }
                    };

                    if raw_lb > self.knn_cutoff_raw(sink.bound(), eps, inv_one_plus_eps) {
                        continue;
                    }

                    let node = self.nodes[nid as usize];
                    if node.is_leaf() {
                        for pos in node.left_or_begin as usize..node.right_or_end as usize {
                            let pt = &self.coords[pos * d..(pos + 1) * d];
                            let raw_d = if is_euclid {
                                euclid_dist_sq_unrolled(q, pt)
                            } else {
                                self.metric.raw_distance(q, pt)
                            };
                            sink.push(raw_d, self.order[pos]);
                        }
                        continue;
                    }

                    let left_id = node.left_or_begin;
                    let right_id = node.right_or_end;
                    let sd = node.split_dim as usize;
                    let qv = q[sd];
                    let old_gap = gaps[sd];
                    let l_gap = if qv > node.left_max {
                        qv - node.left_max
                    } else {
                        old_gap
                    };
                    let r_gap = if qv < node.right_min {
                        node.right_min - qv
                    } else {
                        old_gap
                    };

                    let l_lb = self.advance_child_lb(q, left_id, raw_lb, l_gap, old_gap);
                    let r_lb = self.advance_child_lb(q, right_id, raw_lb, r_gap, old_gap);
                    let cutoff_raw = self.knn_cutoff_raw(sink.bound(), eps, inv_one_plus_eps);

                    if l_lb <= r_lb {
                        push_inc_child(
                            stack,
                            right_id,
                            r_lb,
                            node.split_dim,
                            r_gap,
                            old_gap,
                            cutoff_raw,
                        );
                        push_inc_child(
                            stack,
                            left_id,
                            l_lb,
                            node.split_dim,
                            l_gap,
                            old_gap,
                            cutoff_raw,
                        );
                    } else {
                        push_inc_child(
                            stack,
                            left_id,
                            l_lb,
                            node.split_dim,
                            l_gap,
                            old_gap,
                            cutoff_raw,
                        );
                        push_inc_child(
                            stack,
                            right_id,
                            r_lb,
                            node.split_dim,
                            r_gap,
                            old_gap,
                            cutoff_raw,
                        );
                    }
                }

                sink.write_sorted_with(|raw| self.metric.finalize_distance(raw), idx_row, dist_row);
            },
        );

        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Finds all reference points within closed metric ball `radius` for each query row
    /// using $O(1)$ incremental bounds (never allocates per-node AABBs).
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

    /// Finds all reference points within closed metric ball `radius` over a [`FlatMatrix`].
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
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "radius must be non-negative and non-NaN",
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        if self.nodes.is_empty() || num_queries == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        let d = self.dim;
        let raw_radius = self.metric.raw_from_distance(radius);
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let is_euclid = matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean));
        let stack_cap = (self.height as usize * 3 + 16).min(1024);

        Ok(build_csr_with_scratch(
            num_queries,
            || (Vec::<IncStep>::with_capacity(stack_cap), vec![0.0_f64; d]),
            |(stack, gaps), qi, row_hits| {
                let q = &q_coords[qi * d..(qi + 1) * d];
                stack.clear();
                self.init_root_gaps(q, gaps);
                let root_raw = self.metric.min_raw_point_aabb(q, root_aabb);
                if root_raw <= raw_radius {
                    stack.push(IncStep::Visit {
                        nid: 0,
                        raw_lb: root_raw,
                    });
                }

                while let Some(step) = stack.pop() {
                    let (nid, raw_lb) = match step {
                        IncStep::Restore { dim, old_gap } => {
                            gaps[dim as usize] = old_gap;
                            continue;
                        }
                        IncStep::Visit { nid, raw_lb } => (nid, raw_lb),
                        IncStep::SetAndVisit {
                            nid,
                            raw_lb,
                            dim,
                            new_gap,
                            old_gap,
                        } => {
                            gaps[dim as usize] = new_gap;
                            stack.push(IncStep::Restore { dim, old_gap });
                            (nid, raw_lb)
                        }
                    };
                    let node = self.nodes[nid as usize];
                    if node.is_leaf() {
                        for pos in node.left_or_begin as usize..node.right_or_end as usize {
                            let pt = &self.coords[pos * d..(pos + 1) * d];
                            let raw_d = if is_euclid {
                                euclid_dist_sq_unrolled(q, pt)
                            } else {
                                self.metric.raw_distance(q, pt)
                            };
                            if raw_d <= raw_radius {
                                row_hits
                                    .push((self.metric.finalize_distance(raw_d), self.order[pos]));
                            }
                        }
                        continue;
                    }
                    let left_id = node.left_or_begin;
                    let right_id = node.right_or_end;
                    let sd = node.split_dim as usize;
                    let qv = q[sd];
                    let old_gap = gaps[sd];
                    let l_gap = if qv > node.left_max {
                        qv - node.left_max
                    } else {
                        old_gap
                    };
                    let r_gap = if qv < node.right_min {
                        node.right_min - qv
                    } else {
                        old_gap
                    };
                    let r_lb = self.advance_child_lb(q, right_id, raw_lb, r_gap, old_gap);
                    push_inc_child(
                        stack,
                        right_id,
                        r_lb,
                        node.split_dim,
                        r_gap,
                        old_gap,
                        raw_radius,
                    );
                    let l_lb = self.advance_child_lb(q, left_id, raw_lb, l_gap, old_gap);
                    push_inc_child(
                        stack,
                        left_id,
                        l_lb,
                        node.split_dim,
                        l_gap,
                        old_gap,
                        raw_radius,
                    );
                }
            },
        ))
    }

    /// Counts reference points within closed metric ball `radius` for each query row
    /// using incremental lower and upper bounds (whole-box acceptance without per-node AABBs).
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

    /// Counts reference points within closed metric ball `radius` over a [`FlatMatrix`].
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
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "radius must be non-negative and non-NaN",
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        if self.nodes.is_empty() || num_queries == 0 {
            return Ok(vec![0; num_queries]);
        }

        let d = self.dim;
        let raw_radius = self.metric.raw_from_distance(radius);
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let is_euclid = matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean));
        let stack_cap = (self.height as usize * 3 + 16).min(1024);

        let counts = map_with_scratch(
            num_queries,
            || {
                (
                    Vec::<CountStep>::with_capacity(stack_cap),
                    vec![0.0_f64; d],
                    vec![0.0_f64; d],
                    vec![0.0_f64; d],
                )
            },
            |(stack, gaps, bmin, bmax), qi| {
                let q = &q_coords[qi * d..(qi + 1) * d];
                let mut cnt = 0usize;
                stack.clear();
                bmin.copy_from_slice(&self.root_min);
                bmax.copy_from_slice(&self.root_max);
                self.init_root_gaps(q, gaps);
                let root_min_raw = self.metric.min_raw_point_aabb(q, root_aabb);
                let root_max_raw = self.metric.max_raw_point_aabb(q, root_aabb);
                if root_min_raw <= raw_radius {
                    stack.push(CountStep::Visit {
                        nid: 0,
                        min_raw: root_min_raw,
                        max_raw: root_max_raw,
                    });
                }

                while let Some(step) = stack.pop() {
                    let (nid, min_raw, max_raw) = match step {
                        CountStep::Restore {
                            dim,
                            old_gap,
                            old_lo,
                            old_hi,
                        } => {
                            let j = dim as usize;
                            gaps[j] = old_gap;
                            bmin[j] = old_lo;
                            bmax[j] = old_hi;
                            continue;
                        }
                        CountStep::Visit {
                            nid,
                            min_raw,
                            max_raw,
                        } => (nid, min_raw, max_raw),
                        CountStep::Enter {
                            nid,
                            min_raw,
                            max_raw,
                            dim,
                            new_gap,
                            old_gap,
                            new_lo,
                            new_hi,
                            old_lo,
                            old_hi,
                        } => {
                            let j = dim as usize;
                            gaps[j] = new_gap;
                            bmin[j] = new_lo;
                            bmax[j] = new_hi;
                            stack.push(CountStep::Restore {
                                dim,
                                old_gap,
                                old_lo,
                                old_hi,
                            });
                            (nid, min_raw, max_raw)
                        }
                    };
                    let node = self.nodes[nid as usize];
                    if max_raw <= raw_radius {
                        cnt += node.count as usize;
                        continue;
                    }
                    if node.is_leaf() {
                        for pos in node.left_or_begin as usize..node.right_or_end as usize {
                            let pt = &self.coords[pos * d..(pos + 1) * d];
                            let raw_d = if is_euclid {
                                euclid_dist_sq_unrolled(q, pt)
                            } else {
                                self.metric.raw_distance(q, pt)
                            };
                            if raw_d <= raw_radius {
                                cnt += 1;
                            }
                        }
                        continue;
                    }
                    let left_id = node.left_or_begin;
                    let right_id = node.right_or_end;
                    let sd = node.split_dim as usize;
                    let qv = q[sd];
                    let old_gap = gaps[sd];
                    let old_lo = bmin[sd];
                    let old_hi = bmax[sd];
                    let old_max_gap = (qv - old_lo).abs().max((old_hi - qv).abs());

                    // Right child: [right_min, old_hi]
                    let r_lo = node.right_min.max(old_lo);
                    let r_gap = if qv < r_lo { r_lo - qv } else { old_gap };
                    let r_min_raw = if r_gap > old_gap {
                        self.metric
                            .advance_aabb_raw(min_raw, r_gap, old_gap)
                            .unwrap_or_else(|| {
                                self.metric.min_raw_point_aabb(q, self.node_aabb(right_id))
                            })
                    } else {
                        min_raw
                    };
                    if r_min_raw <= raw_radius {
                        let r_max_gap = (qv - r_lo).abs().max((old_hi - qv).abs());
                        let r_max_raw =
                            self.metric
                                .shrink_aabb_max_raw(max_raw, r_max_gap, old_max_gap);
                        stack.push(CountStep::Enter {
                            nid: right_id,
                            min_raw: r_min_raw,
                            max_raw: r_max_raw,
                            dim: node.split_dim,
                            new_gap: r_gap,
                            old_gap,
                            new_lo: r_lo,
                            new_hi: old_hi,
                            old_lo,
                            old_hi,
                        });
                    }

                    // Left child: [old_lo, left_max]
                    let l_hi = node.left_max.min(old_hi);
                    let l_gap = if qv > l_hi { qv - l_hi } else { old_gap };
                    let l_min_raw = if l_gap > old_gap {
                        self.metric
                            .advance_aabb_raw(min_raw, l_gap, old_gap)
                            .unwrap_or_else(|| {
                                self.metric.min_raw_point_aabb(q, self.node_aabb(left_id))
                            })
                    } else {
                        min_raw
                    };
                    if l_min_raw <= raw_radius {
                        let l_max_gap = (qv - old_lo).abs().max((l_hi - qv).abs());
                        let l_max_raw =
                            self.metric
                                .shrink_aabb_max_raw(max_raw, l_max_gap, old_max_gap);
                        stack.push(CountStep::Enter {
                            nid: left_id,
                            min_raw: l_min_raw,
                            max_raw: l_max_raw,
                            dim: node.split_dim,
                            new_gap: l_gap,
                            old_gap,
                            new_lo: old_lo,
                            new_hi: l_hi,
                            old_lo,
                            old_hi,
                        });
                    }
                }
                cnt
            },
        );
        Ok(counts)
    }

    /// Returns sorted caller indices of all points inside the closed box `[low, high]`
    /// using $O(1)$-per-node incremental box tracking without allocating per-node AABBs.
    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<PointId>, TreeError> {
        if low.len() != self.dim || high.len() != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: low.len().max(high.len()),
            });
        }
        ensure_all_finite(low, "low")?;
        ensure_all_finite(high, "high")?;
        for d in 0..self.dim {
            if low[d] > high[d] {
                return Err(TreeError::InvalidParameter(err_msg!(
                    "box lower bound exceeds upper bound",
                    "low[{d}] ({}) must be <= high[{d}] ({})",
                    low[d],
                    high[d]
                )));
            }
        }
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }
        let d = self.dim;
        let mut bmin = self.root_min.clone();
        let mut bmax = self.root_max.clone();
        let mut n_uncontained = 0usize;
        for j in 0..d {
            if bmax[j] < low[j] || bmin[j] > high[j] {
                return Ok(Vec::new());
            }
            if bmin[j] < low[j] || bmax[j] > high[j] {
                n_uncontained += 1;
            }
        }

        let mut hits = Vec::new();
        let mut stack = Vec::with_capacity((self.height as usize * 3 + 16).min(1024));
        stack.push(BoxStep::Visit {
            nid: 0,
            uncontained: n_uncontained,
        });

        while let Some(step) = stack.pop() {
            let (nid, uncontained) = match step {
                BoxStep::Restore {
                    dim,
                    old_lo,
                    old_hi,
                } => {
                    let j = dim as usize;
                    bmin[j] = old_lo;
                    bmax[j] = old_hi;
                    continue;
                }
                BoxStep::Visit { nid, uncontained } => (nid, uncontained),
                BoxStep::Enter {
                    nid,
                    uncontained,
                    dim,
                    new_lo,
                    new_hi,
                    old_lo,
                    old_hi,
                } => {
                    let j = dim as usize;
                    bmin[j] = new_lo;
                    bmax[j] = new_hi;
                    stack.push(BoxStep::Restore {
                        dim,
                        old_lo,
                        old_hi,
                    });
                    (nid, uncontained)
                }
            };
            let node = self.nodes[nid as usize];
            if uncontained == 0 {
                let mut cur = nid;
                while !self.nodes[cur as usize].is_leaf() {
                    cur = self.nodes[cur as usize].left_or_begin;
                }
                let begin = self.nodes[cur as usize].left_or_begin as usize;
                hits.extend_from_slice(&self.order[begin..begin + node.count as usize]);
                continue;
            }
            if node.is_leaf() {
                for pos in node.left_or_begin as usize..node.right_or_end as usize {
                    let pt = self.coord_at_pos(pos);
                    if (0..d).all(|j| pt[j] >= low[j] && pt[j] <= high[j]) {
                        hits.push(self.order[pos]);
                    }
                }
                continue;
            }
            let left_id = node.left_or_begin;
            let right_id = node.right_or_end;
            let sd = node.split_dim as usize;
            let old_lo = bmin[sd];
            let old_hi = bmax[sd];
            let was_unc = usize::from(old_lo < low[sd] || old_hi > high[sd]);

            // Right child: [right_min, old_hi]
            let r_lo = node.right_min.max(old_lo);
            if old_hi >= low[sd] && r_lo <= high[sd] {
                let r_unc =
                    uncontained - was_unc + usize::from(r_lo < low[sd] || old_hi > high[sd]);
                stack.push(BoxStep::Enter {
                    nid: right_id,
                    uncontained: r_unc,
                    dim: node.split_dim,
                    new_lo: r_lo,
                    new_hi: old_hi,
                    old_lo,
                    old_hi,
                });
            }
            // Left child: [old_lo, left_max]
            let l_hi = node.left_max.min(old_hi);
            if l_hi >= low[sd] && old_lo <= high[sd] {
                let l_unc =
                    uncontained - was_unc + usize::from(old_lo < low[sd] || l_hi > high[sd]);
                stack.push(BoxStep::Enter {
                    nid: left_id,
                    uncontained: l_unc,
                    dim: node.split_dim,
                    new_lo: old_lo,
                    new_hi: l_hi,
                    old_lo,
                    old_hi,
                });
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }
}

impl<M: Metric> MetricTree for SplitTree<M> {
    #[inline]
    fn root(&self) -> NodeId {
        if self.nodes.is_empty() { NULL_NODE } else { 0 }
    }

    #[inline]
    fn parent(&self, node: NodeId) -> NodeId {
        self.geom_aux().parent[node as usize]
    }

    #[inline]
    fn num_points(&self) -> usize {
        self.n_points
    }

    #[inline]
    fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn is_leaf(&self, node: NodeId) -> bool {
        self.nodes[node as usize].is_leaf()
    }

    #[inline]
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        let n = self.nodes[node as usize];
        if !n.is_leaf() {
            out.push(n.left_or_begin);
            out.push(n.right_or_end);
        }
    }

    #[inline]
    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = self.nodes[node as usize];
        if n.is_leaf() {
            &self.order[n.left_or_begin as usize..n.right_or_end as usize]
        } else {
            let begin = self.geom_aux().points_begin[node as usize] as usize;
            &self.order[begin..begin + n.count as usize]
        }
    }

    #[inline]
    fn num_descendants(&self, node: NodeId) -> usize {
        self.nodes[node as usize].count as usize
    }

    #[inline]
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.geom_aux().enclosing_radius[node as usize]
    }

    #[inline]
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        self.metric
            .distance(self.coord_of_point(self_pt), other.coord_of_point(other_pt))
    }

    #[inline]
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.metric
            .min_dist_aabb_aabb(self.node_aabb(self_node), other.node_aabb(other_node))
    }

    #[inline]
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.metric
            .max_dist_aabb_aabb(self.node_aabb(self_node), other.node_aabb(other_node))
    }

    #[inline]
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        self.metric.min_dist_point_aabb(point, self.node_aabb(node))
    }

    #[inline]
    fn raw_point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        let a = self.coord_of_point(self_pt);
        let b = other.coord_of_point(other_pt);
        if matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean)) {
            euclid_dist_sq_unrolled(a, b)
        } else {
            self.metric.raw_distance(a, b)
        }
    }

    #[inline]
    fn raw_point_distance_at_leaf_pos(
        &self,
        self_node: NodeId,
        self_offset: usize,
        _self_pt: PointId,
        other: &Self,
        other_node: NodeId,
        other_offset: usize,
        _other_pt: PointId,
    ) -> Distance {
        let d = self.dim;
        let qn = self.nodes[self_node as usize];
        let rn = other.nodes[other_node as usize];
        let q_begin = if qn.is_leaf() {
            qn.left_or_begin
        } else {
            self.geom_aux().points_begin[self_node as usize]
        };
        let r_begin = if rn.is_leaf() {
            rn.left_or_begin
        } else {
            other.geom_aux().points_begin[other_node as usize]
        };
        let q_pos = q_begin as usize + self_offset;
        let r_pos = r_begin as usize + other_offset;
        let a = &self.coords[q_pos * d..(q_pos + 1) * d];
        let b = &other.coords[r_pos * d..(r_pos + 1) * d];
        if matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean)) {
            euclid_dist_sq_unrolled(a, b)
        } else {
            self.metric.raw_distance(a, b)
        }
    }

    #[inline]
    fn raw_min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.metric
            .min_raw_aabb_aabb(self.node_aabb(self_node), other.node_aabb(other_node))
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        self.metric.finalize_distance(raw)
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        self.metric.raw_from_distance(dist)
    }
}

// ---------------------------------------------------------------------------
// Hybrid Introsplit + Callahan–Kosaraju Fallback Builder
// ---------------------------------------------------------------------------

/// Top-down in-place fair-split builder with automatic fallback to Callahan–Kosaraju partial split
/// trees on heavily unbalanced subtrees, achieving $O(d n \log n)$ worst-case time and $O(1)$
/// auxiliary build memory on well-conditioned inputs.
struct IntroSplitBuilder<'a> {
    raw_coords: &'a [f64],
    dim: usize,
    nodes: Vec<SplitNode>,
    order: Vec<PointId>,
    root_min: Vec<f64>,
    root_max: Vec<f64>,
    bmin: Vec<f64>,
    bmax: Vec<f64>,
    height: u32,
}

impl<'a> IntroSplitBuilder<'a> {
    fn new(raw_coords: &'a [f64], n_points: usize, dim: usize) -> Self {
        Self {
            raw_coords,
            dim,
            nodes: Vec::with_capacity(2 * n_points),
            order: (0..n_points as PointId).collect(),
            root_min: vec![0.0; dim],
            root_max: vec![0.0; dim],
            bmin: vec![0.0; dim],
            bmax: vec![0.0; dim],
            height: 0,
        }
    }

    #[inline]
    fn point_slice(&self, pid: PointId) -> &'a [f64] {
        let start = pid as usize * self.dim;
        &self.raw_coords[start..start + self.dim]
    }

    #[inline]
    fn coord(&self, pid: PointId, d: usize) -> f64 {
        self.raw_coords[pid as usize * self.dim + d]
    }

    #[inline]
    fn push_leaf(&mut self, begin: usize, end: usize) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(SplitNode {
            left_max: f64::NAN,
            right_min: f64::NAN,
            left_or_begin: begin as u32,
            right_or_end: end as u32,
            split_dim: u32::MAX,
            count: (end - begin) as u32,
        });
        id
    }

    fn build_root(&mut self) {
        let n = self.order.len();
        self.build_range(0, n, 0, 0);
    }

    fn build_range(&mut self, begin: usize, end: usize, depth: u32, bad_streak: u32) -> NodeId {
        let m = end - begin;
        debug_assert!(m >= 1);
        if depth > self.height {
            self.height = depth;
        }
        if m == 1 {
            return self.push_leaf(begin, end);
        }
        if bad_streak >= INTRO_BAD_STREAK_LIMIT && m > SMALL_DIRECT_CUTOFF {
            return self.build_fallback_ck(begin, end, depth);
        }

        let d = self.dim;
        let first_pt = self.point_slice(self.order[begin]);
        self.bmin.copy_from_slice(first_pt);
        self.bmax.copy_from_slice(first_pt);
        for &pid in &self.order[begin + 1..end] {
            let pt = self.point_slice(pid);
            for j in 0..d {
                let v = pt[j];
                if v < self.bmin[j] {
                    self.bmin[j] = v;
                }
                if v > self.bmax[j] {
                    self.bmax[j] = v;
                }
            }
        }
        if depth == 0 {
            self.root_min.copy_from_slice(&self.bmin);
            self.root_max.copy_from_slice(&self.bmax);
        }

        let mut best_d = 0usize;
        let mut best_min = 0.0_f64;
        let mut best_max = 0.0_f64;
        let mut best_side = -1.0_f64;
        for j in 0..d {
            let lo = self.bmin[j];
            let hi = self.bmax[j];
            let side = hi - lo;
            if side > best_side {
                best_side = side;
                best_d = j;
                best_min = lo;
                best_max = hi;
            }
        }
        if best_side <= 0.0 {
            return self.push_leaf(begin, end);
        }

        let mid = 0.5 * (best_min + best_max);
        let strict_mid = mid > best_min && mid < best_max;
        let mut i = begin;
        let mut j = end;
        let mut left_max = f64::NEG_INFINITY;
        let mut right_min = f64::INFINITY;
        while i < j {
            let v = self.coord(self.order[i], best_d);
            let go_left = if strict_mid { v < mid } else { v <= best_min };
            if go_left {
                left_max = left_max.max(v);
                i += 1;
            } else {
                right_min = right_min.min(v);
                j -= 1;
                self.order.swap(i, j);
            }
        }
        if i == begin || i == end {
            return self.push_leaf(begin, end);
        }

        let nid = self.nodes.len() as NodeId;
        self.nodes.push(SplitNode {
            left_max,
            right_min,
            left_or_begin: NULL_NODE,
            right_or_end: NULL_NODE,
            split_dim: best_d as u32,
            count: m as u32,
        });

        let left_len = i - begin;
        let right_len = end - i;
        let left_streak = if left_len * 8 > m * 7 {
            bad_streak + 1
        } else {
            0
        };
        let right_streak = if right_len * 8 > m * 7 {
            bad_streak + 1
        } else {
            0
        };

        let left_id = self.build_range(begin, i, depth + 1, left_streak);
        let right_id = self.build_range(i, end, depth + 1, right_streak);
        self.nodes[nid as usize].left_or_begin = left_id;
        self.nodes[nid as usize].right_or_end = right_id;
        nid
    }

    /// Runs Callahan–Kosaraju's worst-case $O(d m \log m)$ partial split tree on `order[begin..end]`
    /// and emits DFS-preorder [`SplitNode`]s directly into `self.nodes`.
    fn build_fallback_ck(&mut self, begin: usize, end: usize, base_depth: u32) -> NodeId {
        let sub_pids: Vec<PointId> = self.order[begin..end].to_vec();
        let dim = self.dim;

        #[cfg(feature = "parallel")]
        let sorted: Vec<Vec<u32>> = if dim >= 2 && sub_pids.len() >= 1024 {
            use rayon::prelude::*;
            let m = sub_pids.len();
            (0..dim)
                .into_par_iter()
                .map(|d| {
                    let mut idx: Vec<u32> = (0..m as u32).collect();
                    idx.sort_unstable_by(|&a, &b| {
                        let pa = sub_pids[a as usize];
                        let pb = sub_pids[b as usize];
                        let va = self.raw_coords[pa as usize * dim + d];
                        let vb = self.raw_coords[pb as usize * dim + d];
                        va.total_cmp(&vb).then_with(|| pa.cmp(&pb))
                    });
                    idx
                })
                .collect()
        } else {
            sort_sub_axes_sequential(self.raw_coords, &sub_pids, dim)
        };
        #[cfg(not(feature = "parallel"))]
        let sorted = sort_sub_axes_sequential(self.raw_coords, &sub_pids, dim);

        let mut ck = CkFallback::new(self.raw_coords, &sub_pids, dim);
        let raw_root = ck.build_subset(sorted);

        let root_new_id = self.nodes.len() as NodeId;
        let mut write_cursor = begin;
        enum Frame {
            Enter {
                raw: NodeId,
                parent: NodeId,
                depth: u32,
                is_left: bool,
            },
            Exit {
                new_id: NodeId,
                begin_cursor: usize,
            },
        }
        let mut stack = vec![Frame::Enter {
            raw: raw_root,
            parent: NULL_NODE,
            depth: base_depth,
            is_left: false,
        }];

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter {
                    raw,
                    parent,
                    depth,
                    is_left,
                } => {
                    let new_id = self.nodes.len() as NodeId;
                    if depth > self.height {
                        self.height = depth;
                    }
                    if parent != NULL_NODE {
                        if is_left {
                            self.nodes[parent as usize].left_or_begin = new_id;
                        } else {
                            self.nodes[parent as usize].right_or_end = new_id;
                        }
                    }
                    let rn = ck.raw_nodes[raw as usize];
                    if rn.left == NULL_NODE {
                        let lb = write_cursor as u32;
                        for &local_id in &ck.leaf_pool[rn.leaf_begin as usize..rn.leaf_end as usize]
                        {
                            self.order[write_cursor] = sub_pids[local_id as usize];
                            write_cursor += 1;
                        }
                        let le = write_cursor as u32;
                        self.nodes.push(SplitNode {
                            left_max: f64::NAN,
                            right_min: f64::NAN,
                            left_or_begin: lb,
                            right_or_end: le,
                            split_dim: u32::MAX,
                            count: le - lb,
                        });
                    } else {
                        let begin_cursor = write_cursor;
                        self.nodes.push(SplitNode {
                            left_max: rn.left_max,
                            right_min: rn.right_min,
                            left_or_begin: NULL_NODE,
                            right_or_end: NULL_NODE,
                            split_dim: rn.split_dim,
                            count: 0,
                        });
                        stack.push(Frame::Exit {
                            new_id,
                            begin_cursor,
                        });
                        stack.push(Frame::Enter {
                            raw: rn.right,
                            parent: new_id,
                            depth: depth + 1,
                            is_left: false,
                        });
                        stack.push(Frame::Enter {
                            raw: rn.left,
                            parent: new_id,
                            depth: depth + 1,
                            is_left: true,
                        });
                    }
                }
                Frame::Exit {
                    new_id,
                    begin_cursor,
                } => {
                    self.nodes[new_id as usize].count = (write_cursor - begin_cursor) as u32;
                }
            }
        }
        debug_assert_eq!(write_cursor, end);
        root_new_id
    }

    /// Finalizes the [`SplitTree`] by dropping scratch buffers and gathering tree-ordered coords.
    fn finish<M: Metric>(self, metric: M) -> SplitTree<M> {
        let Self {
            raw_coords,
            dim,
            nodes,
            order,
            root_min,
            root_max,
            bmin,
            bmax,
            height,
        } = self;
        drop(bmin);
        drop(bmax);

        let n_points = order.len();
        let mut coords = Vec::with_capacity(n_points * dim);
        for &pid in &order {
            let src = pid as usize * dim;
            coords.extend_from_slice(&raw_coords[src..src + dim]);
        }

        SplitTree {
            metric,
            layout: TreeLayout::Dfs,
            n_points,
            dim,
            height,
            nodes,
            root_min,
            root_max,
            geom_aux: OnceLock::new(),
            order,
            coords,
        }
    }
}

/// Internal copyable raw node built during the Callahan–Kosaraju partial-split-tree fallback.
#[derive(Clone, Copy)]
struct RawNode {
    left_max: f64,
    right_min: f64,
    left: NodeId,
    right: NodeId,
    split_dim: u32,
    leaf_begin: u32,
    leaf_end: u32,
}

/// Scratch builder implementing Callahan–Kosaraju's worst-case $O(d m \log m)$ partial split tree
/// with a flat `leaf_pool`, direct in-place small-subset splitting, and reused scratch buffers.
struct CkFallback<'a> {
    raw_coords: &'a [f64],
    sub_pids: &'a [PointId],
    dim: usize,
    raw_nodes: Vec<RawNode>,
    leaf_pool: Vec<u32>,
    /// Reusable map `subset local ID -> active slot in current recursion level`.
    local_idx: Vec<u32>,
    /// Reusable scratch buffer for `build_subset` (prevents repeated `O(d m)` allocations).
    small_slots: Vec<u32>,
}

impl<'a> CkFallback<'a> {
    fn new(raw_coords: &'a [f64], sub_pids: &'a [PointId], dim: usize) -> Self {
        let m = sub_pids.len();
        Self {
            raw_coords,
            sub_pids,
            dim,
            raw_nodes: Vec::with_capacity(2 * m),
            leaf_pool: Vec::with_capacity(m),
            local_idx: vec![0; m],
            small_slots: Vec::new(),
        }
    }

    #[inline]
    fn coord(&self, local_id: u32, d: usize) -> f64 {
        let pid = self.sub_pids[local_id as usize];
        self.raw_coords[pid as usize * self.dim + d]
    }

    fn push_leaf(&mut self, pts: &[u32]) -> NodeId {
        let id = self.raw_nodes.len() as NodeId;
        let leaf_begin = self.leaf_pool.len() as u32;
        self.leaf_pool.extend_from_slice(pts);
        let leaf_end = self.leaf_pool.len() as u32;
        self.raw_nodes.push(RawNode {
            left_max: f64::NAN,
            right_min: f64::NAN,
            left: NULL_NODE,
            right: NULL_NODE,
            split_dim: u32::MAX,
            leaf_begin,
            leaf_end,
        });
        id
    }

    fn push_internal(&mut self, split_dim: u32, left_max: f64, right_min: f64) -> NodeId {
        let id = self.raw_nodes.len() as NodeId;
        self.raw_nodes.push(RawNode {
            left_max,
            right_min,
            left: NULL_NODE,
            right: NULL_NODE,
            split_dim,
            leaf_begin: 0,
            leaf_end: 0,
        });
        id
    }

    /// Direct zero-allocation in-place fair-split builder for small subsets (`m <= 64`).
    fn build_small_direct(&mut self, pts: &mut [u32]) -> NodeId {
        let m = pts.len();
        debug_assert!(m >= 1);
        if m == 1 {
            return self.push_leaf(pts);
        }
        let dim = self.dim;
        let mut best_d = 0usize;
        let mut best_min = 0.0_f64;
        let mut best_max = 0.0_f64;
        let mut best_side = -1.0_f64;

        for d in 0..dim {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &lid in pts.iter() {
                let v = self.coord(lid, d);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let side = hi - lo;
            if side > best_side {
                best_side = side;
                best_d = d;
                best_min = lo;
                best_max = hi;
            }
        }
        if best_side <= 0.0 {
            return self.push_leaf(pts);
        }

        let mid = 0.5 * (best_min + best_max);
        let strict_mid = mid > best_min && mid < best_max;
        let mut i = 0usize;
        let mut j = m;
        let mut left_max = f64::NEG_INFINITY;
        let mut right_min = f64::INFINITY;
        while i < j {
            let v = self.coord(pts[i], best_d);
            let go_left = if strict_mid { v < mid } else { v <= best_min };
            if go_left {
                left_max = left_max.max(v);
                i += 1;
            } else {
                right_min = right_min.min(v);
                j -= 1;
                pts.swap(i, j);
            }
        }
        if i == 0 || i == m {
            return self.push_leaf(pts);
        }

        let nid = self.push_internal(best_d as u32, left_max, right_min);
        let (left_slice, right_slice) = pts.split_at_mut(i);
        let left_id = self.build_small_direct(left_slice);
        let right_id = self.build_small_direct(right_slice);
        self.raw_nodes[nid as usize].left = left_id;
        self.raw_nodes[nid as usize].right = right_id;
        nid
    }

    /// Recursively constructs a fair split tree on a subset represented by $d$ sorted index lists.
    fn build_subset(&mut self, mut lists: Vec<Vec<u32>>) -> NodeId {
        let m = lists[0].len();
        debug_assert!(m >= 1);
        if m <= SMALL_DIRECT_CUTOFF {
            let mut pts = std::mem::take(&mut lists[0]);
            drop(lists);
            return self.build_small_direct(&mut pts);
        }

        // Map each point in this subset to a compact local slot `0..m`.
        let slot_to_lid = &lists[0];
        for (slot, &lid) in slot_to_lid.iter().enumerate() {
            self.local_idx[lid as usize] = slot as u32;
        }

        // Build d flat doubly-linked lists over local slots `0..m` in O(d m).
        let dim = self.dim;
        let mut prev = vec![NULL_NODE; dim * m];
        let mut next = vec![NULL_NODE; dim * m];
        let mut head = vec![NULL_NODE; dim];
        let mut tail = vec![NULL_NODE; dim];
        for d in 0..dim {
            let base = d * m;
            let list = &lists[d];
            head[d] = self.local_idx[list[0] as usize];
            tail[d] = self.local_idx[list[m - 1] as usize];
            for k in 0..m {
                let s = self.local_idx[list[k] as usize];
                if k > 0 {
                    prev[base + s as usize] = self.local_idx[list[k - 1] as usize];
                }
                if k + 1 < m {
                    next[base + s as usize] = self.local_idx[list[k + 1] as usize];
                }
            }
        }

        let mut bucket = vec![u32::MAX; m];
        let mut bucket_sizes: Vec<usize> = Vec::new();
        // Records (internal_node_id, small_is_left, small_bucket_id) along the heavy spine.
        let mut spine: Vec<(NodeId, bool, usize)> = Vec::new();
        let mut active_count = m;
        let half = m / 2;
        let mut remaining_is_dup = false;

        while active_count > half && active_count > 1 {
            // Find tight bounding box and longest axis in O(d).
            let mut best_d = 0usize;
            let mut best_min = 0.0_f64;
            let mut best_max = 0.0_f64;
            let mut best_side = -1.0_f64;
            for d in 0..dim {
                let lo_val = self.coord(slot_to_lid[head[d] as usize], d);
                let hi_val = self.coord(slot_to_lid[tail[d] as usize], d);
                let side = hi_val - lo_val;
                if side > best_side {
                    best_side = side;
                    best_d = d;
                    best_min = lo_val;
                    best_max = hi_val;
                }
            }
            if best_side <= 0.0 {
                remaining_is_dup = true;
                break;
            }

            let mid = 0.5 * (best_min + best_max);
            let strict_mid = mid > best_min && mid < best_max;
            let is_left = |slot: u32| -> bool {
                let v = self.coord(slot_to_lid[slot as usize], best_d);
                if strict_mid { v < mid } else { v <= best_min }
            };

            // Lockstep walk from both ends of sorted list `best_d` to isolate the smaller side
            // in O(|smaller_side|) steps.
            let base = best_d * m;
            let mut left_end = head[best_d];
            let mut right_start = tail[best_d];
            let mut ln = next[base + left_end as usize];
            let mut rp = prev[base + right_start as usize];
            while ln != NULL_NODE && is_left(ln) && rp != NULL_NODE && !is_left(rp) {
                left_end = ln;
                ln = next[base + left_end as usize];
                right_start = rp;
                rp = prev[base + right_start as usize];
            }

            let small_is_left = ln == NULL_NODE || !is_left(ln);
            let (left_max, right_min) = if small_is_left {
                let l_max = self.coord(slot_to_lid[left_end as usize], best_d);
                let r_min = if ln != NULL_NODE {
                    self.coord(slot_to_lid[ln as usize], best_d)
                } else {
                    best_max
                };
                (l_max, r_min)
            } else {
                let r_min = self.coord(slot_to_lid[right_start as usize], best_d);
                let l_max = if rp != NULL_NODE {
                    self.coord(slot_to_lid[rp as usize], best_d)
                } else {
                    best_min
                };
                (l_max, r_min)
            };

            self.small_slots.clear();
            if small_is_left {
                let mut cur = head[best_d];
                loop {
                    self.small_slots.push(cur);
                    if cur == left_end {
                        break;
                    }
                    cur = next[base + cur as usize];
                }
            } else {
                let mut cur = right_start;
                while cur != NULL_NODE {
                    self.small_slots.push(cur);
                    cur = next[base + cur as usize];
                }
            }

            // Unlink every point in `small_slots` from all d doubly-linked lists in O(d |B|).
            let b_id = bucket_sizes.len();
            bucket_sizes.push(self.small_slots.len());
            for &s in &self.small_slots {
                bucket[s as usize] = b_id as u32;
                for d in 0..dim {
                    let db = d * m;
                    let p = prev[db + s as usize];
                    let n = next[db + s as usize];
                    if p != NULL_NODE {
                        next[db + p as usize] = n;
                    } else {
                        head[d] = n;
                    }
                    if n != NULL_NODE {
                        prev[db + n as usize] = p;
                    } else {
                        tail[d] = p;
                    }
                }
            }
            active_count -= self.small_slots.len();
            let nid = self.push_internal(best_d as u32, left_max, right_min);
            spine.push((nid, small_is_left, b_id));
        }

        // All remaining active points form the terminal bucket at the bottom of the heavy spine.
        let final_bucket_id = bucket_sizes.len();
        bucket_sizes.push(active_count);
        let mut cur = head[0];
        while cur != NULL_NODE {
            bucket[cur as usize] = final_bucket_id as u32;
            cur = next[cur as usize];
        }

        // Free DLL arrays BEFORE distributing sorted sublists so peak memory stays minimal.
        drop(prev);
        drop(next);
        drop(head);
        drop(tail);

        // Small buckets (`sz <= 64`) and duplicate terminal buckets only need 1 list (from dim 0);
        // large buckets receive all `dim` sorted lists without re-sorting.
        let num_buckets = bucket_sizes.len();
        let needs_all_dims = |b: usize| -> bool {
            bucket_sizes[b] > SMALL_DIRECT_CUTOFF && !(b == final_bucket_id && remaining_is_dup)
        };
        let mut sub_lists: Vec<Vec<Vec<u32>>> = (0..num_buckets)
            .map(|b| {
                let sz = bucket_sizes[b];
                if needs_all_dims(b) {
                    (0..dim).map(|_| Vec::with_capacity(sz)).collect()
                } else {
                    vec![Vec::with_capacity(sz)]
                }
            })
            .collect();

        // Distribute dimension 0 into every bucket, then remaining dimensions only into large buckets.
        for (d, list) in lists.into_iter().enumerate() {
            if d == 0 {
                for lid in list {
                    let b = bucket[self.local_idx[lid as usize] as usize] as usize;
                    sub_lists[b][0].push(lid);
                }
            } else {
                for lid in list {
                    let b = bucket[self.local_idx[lid as usize] as usize] as usize;
                    if sub_lists[b].len() > 1 {
                        sub_lists[b][d].push(lid);
                    }
                }
            }
        }
        drop(bucket);

        let mut bucket_roots = vec![NULL_NODE; num_buckets];
        for (b, mut sub) in sub_lists.into_iter().enumerate() {
            if b == final_bucket_id && remaining_is_dup {
                let pts = sub.into_iter().next().unwrap_or_default();
                bucket_roots[b] = self.push_leaf(&pts);
            } else if sub.len() == 1 {
                bucket_roots[b] = self.build_small_direct(&mut sub[0]);
            } else {
                bucket_roots[b] = self.build_subset(sub);
            }
        }

        if spine.is_empty() {
            return bucket_roots[final_bucket_id];
        }

        // Stitch the heavy spine bottom-up.
        let mut heavy_child = bucket_roots[final_bucket_id];
        for &(nid, small_is_left, b_id) in spine.iter().rev() {
            let small_child = bucket_roots[b_id];
            let node = &mut self.raw_nodes[nid as usize];
            if small_is_left {
                node.left = small_child;
                node.right = heavy_child;
            } else {
                node.left = heavy_child;
                node.right = small_child;
            }
            heavy_child = nid;
        }
        spine[0].0
    }
}

// ---------------------------------------------------------------------------
// Iterative Incremental Traversal Frames & Fast Single-Query k-NN Sink
// ---------------------------------------------------------------------------

enum IncStep {
    Visit {
        nid: NodeId,
        raw_lb: f64,
    },
    SetAndVisit {
        nid: NodeId,
        raw_lb: f64,
        dim: u32,
        new_gap: f64,
        old_gap: f64,
    },
    Restore {
        dim: u32,
        old_gap: f64,
    },
}

enum CountStep {
    Visit {
        nid: NodeId,
        min_raw: f64,
        max_raw: f64,
    },
    Enter {
        nid: NodeId,
        min_raw: f64,
        max_raw: f64,
        dim: u32,
        new_gap: f64,
        old_gap: f64,
        new_lo: f64,
        new_hi: f64,
        old_lo: f64,
        old_hi: f64,
    },
    Restore {
        dim: u32,
        old_gap: f64,
        old_lo: f64,
        old_hi: f64,
    },
}

enum BoxStep {
    Visit {
        nid: NodeId,
        uncontained: usize,
    },
    Enter {
        nid: NodeId,
        uncontained: usize,
        dim: u32,
        new_lo: f64,
        new_hi: f64,
        old_lo: f64,
        old_hi: f64,
    },
    Restore {
        dim: u32,
        old_lo: f64,
        old_hi: f64,
    },
}

#[inline(always)]
fn push_inc_child(
    stack: &mut Vec<IncStep>,
    cid: NodeId,
    clb: f64,
    dim: u32,
    cgap: f64,
    old_gap: f64,
    cutoff_raw: f64,
) {
    if clb <= cutoff_raw {
        if cgap > old_gap {
            stack.push(IncStep::SetAndVisit {
                nid: cid,
                raw_lb: clb,
                dim,
                new_gap: cgap,
                old_gap,
            });
        } else {
            stack.push(IncStep::Visit {
                nid: cid,
                raw_lb: clb,
            });
        }
    }
}

fn sort_sub_axes_sequential(raw_coords: &[f64], sub_pids: &[PointId], dim: usize) -> Vec<Vec<u32>> {
    let m = sub_pids.len();
    let mut sorted = Vec::with_capacity(dim);
    for d in 0..dim {
        let mut idx: Vec<u32> = (0..m as u32).collect();
        idx.sort_unstable_by(|&a, &b| {
            let pa = sub_pids[a as usize];
            let pb = sub_pids[b as usize];
            let va = raw_coords[pa as usize * dim + d];
            let vb = raw_coords[pb as usize * dim + d];
            va.total_cmp(&vb).then_with(|| pa.cmp(&pb))
        });
        sorted.push(idx);
    }
    sorted
}

#[cfg(test)]
mod size_tests {
    use super::SplitNode;

    #[test]
    fn split_node_is_32_bytes() {
        assert_eq!(std::mem::size_of::<SplitNode>(), 32);
    }
}
