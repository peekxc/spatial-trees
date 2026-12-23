//! Exact and approximate greedy permutations (Gonzalez, Clarkson Neighbor Graph, and
//! divide-and-conquer Finite Voronoi Method) and binary greedy trees
//! (Chubet, Parikh, Sheehy, & Sheth, SOSA 2023).
//!
//! A greedy permutation $(p_0, \dots, p_{n-1})$ of a finite metric space $(P, d)$ repeatedly
//! selects the point farthest from its nearest already-selected predecessor $\pi(p_i)$.
//! Splitting each predecessor's leaf into `(left = predecessor, right = new point)` yields
//! a $2n - 1$ node binary hereditary ball tree whose nodes store only `(center, radius,
//! children)` and satisfy exact triangle-inequality bounds across arbitrary metric spaces.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::OnceLock;

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

use crate::inspect::GreedyTreeStructure;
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
use crate::veb::{TreeLayout, compact_binary_arena};

/// Metric specification supported by [`GreedyTree`] and [`compute_greedy_permutation`].
pub type GreedyMetric = GeneralMetric;

/// Base subproblem size for divide-and-conquer FVM recursion.
const FVM_BASE_SIZE: usize = 512;

/// Floating-point safety factor for triangle-inequality neighbor retention and cell/point skips.
const TRI_TOL: f64 = 1.0 + 1e-12;

/// Construction algorithm used to compute a greedy permutation and build a [`GreedyTree`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GreedyMethod {
    /// Automatically dispatches to [`Self::Gonzalez`] for small inputs or short prefixes,
    /// [`Self::Fvm`] for large multi-core builds, and [`Self::Clarkson`] (with adaptive
    /// high-dimension Gonzalez fallback) otherwise.
    #[default]
    Auto,
    /// Flat vectorized Gonzalez farthest-point traversal ($O(n m)$ / $O(n^2)$).
    Gonzalez,
    /// Clarkson local Neighbor Graph with intrusive cell lists and 2-level triangle pruning
    /// ($2^{O(\text{ddim})} n \log \Delta$).
    Clarkson,
    /// Divide-and-conquer Finite Voronoi Method tree merge ($2^{O(\text{ddim})} n \log n$,
    /// spread-independent and parallelizable).
    Fvm,
}

impl GreedyMethod {
    /// Parses a canonical builder name (`"auto"`, `"gonzalez"`, `"clarkson"`, or `"fvm"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "auto" => Ok(Self::Auto),
            "gonzalez" => Ok(Self::Gonzalez),
            "clarkson" => Ok(Self::Clarkson),
            "fvm" => Ok(Self::Fvm),
            other => Err(TreeError::InvalidParameter(format!(
                "method must be 'auto', 'gonzalez', 'clarkson', or 'fvm', got '{other}'"
            ))),
        }
    }

    /// Returns the canonical lowercase string identifier for this builder.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gonzalez => "gonzalez",
            Self::Clarkson => "clarkson",
            Self::Fvm => "fvm",
        }
    }
}

/// Configuration options for greedy permutation computation and [`GreedyTree`] construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreedyBuildOptions {
    /// Permutation construction algorithm (`Auto`, `Gonzalez`, `Clarkson`, or `Fvm`).
    pub method: GreedyMethod,
    /// Approximation factor $\alpha \ge 1.0$ (`1.0` guarantees an exact greedy permutation).
    pub approx: Distance,
    /// Optional prefix length cap (used by [`compute_greedy_permutation_with_options`]).
    pub max_points: Option<usize>,
    /// Optional minimum insertion-radius threshold (used by [`compute_greedy_permutation_with_options`]).
    pub min_radius: Option<Distance>,
}

impl Default for GreedyBuildOptions {
    fn default() -> Self {
        Self {
            method: GreedyMethod::Auto,
            approx: 1.0,
            max_points: None,
            min_radius: None,
        }
    }
}

impl GreedyBuildOptions {
    /// Validates `approx` and optional `min_radius`.
    pub fn validate(&self) -> Result<(), TreeError> {
        if !self.approx.is_finite() || self.approx < 1.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "approx must be finite and >= 1.0",
                "approx must be finite and >= 1.0, got {}",
                self.approx
            )));
        }
        if let Some(mr) = self.min_radius
            && (mr.is_nan() || mr < 0.0)
        {
            return Err(TreeError::InvalidParameter(err_msg!(
                "min_radius must be non-negative and non-NaN",
                "min_radius must be non-negative and non-NaN, got {mr}"
            )));
        }
        Ok(())
    }
}

/// Result of computing an exact or approximate greedy permutation (farthest-point ordering) over $(P, d)$.
#[derive(Debug, Clone, PartialEq)]
pub struct GreedyPermutation {
    /// Point indices $(p_0, \dots, p_{m-1})$ in greedy insertion order.
    pub order: Vec<PointId>,
    /// Predecessor $\pi(p_i)$ among $\{p_0, \dots, p_{i-1}\}$ (`u32::MAX` for $i = 0$).
    pub predecessors: Vec<PointId>,
    /// Insertion radii $r_i = d(p_i, \pi(p_i))$ (`f64::INFINITY` for $i = 0$).
    pub radii: Vec<Distance>,
}

/// Compact 24-byte node stored contiguously inside a [`GreedyTree`] arena.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreedyNode {
    /// Exact maximum distance from `center` to any leaf point in this subtree.
    pub radius: Distance,
    /// Caller point ID serving as this ball's center.
    pub center: PointId,
    /// Left child node ID (`NULL_NODE` for leaves); shares `center` with parent.
    pub left: NodeId,
    /// Right child node ID (`NULL_NODE` for leaves).
    pub right: NodeId,
    /// Cached distance `d(parent.center, right.center)` stored on each right child (`0.0` for
    /// root and left children) for two-sided triangle-inequality pruning before evaluating
    /// `d(q, right.center)`.
    pub parent_dist: f32,
}

impl GreedyNode {
    /// Returns `true` when this node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }
}

/// Lazy auxiliary arrays materialized on first demand for dual-tree traversals, `count_radius`,
/// `verify_invariants`, and `structure`.
#[derive(Debug, Clone)]
struct GreedyDualAux {
    parent: Vec<NodeId>,
    points_begin: Vec<u32>,
    points_end: Vec<u32>,
    depth: Vec<u32>,
    leaf_order: Vec<PointId>,
}

/// Binary hereditary ball tree built over a greedy permutation (Chubet et al., SOSA 2023).
///
/// Implements [`MetricTree`] across arbitrary metric spaces (Euclidean, $L_p$, cosine, and
/// precomputed finite metrics), supporting exact and $\epsilon$-approximate $k$-NN, radius
/// queries, dual-tree traversals, Dual-Tree Borůvka MST, and instant $r$-net extraction.
#[derive(Debug)]
pub struct GreedyTree {
    metric: GreedyMetric,
    layout: TreeLayout,
    approx: Distance,
    n_points: usize,
    dim: usize,
    height: u32,
    /// Flat row-major `(n_points, dim)` coordinates in caller order (empty for Precomputed).
    coords: Vec<f64>,
    /// Pre-transformed coordinates for fast exact non-$L_p$ distance evaluation.
    prepared: PreparedCoords,
    /// Underlying exact or $\alpha$-approximate greedy permutation.
    permutation: GreedyPermutation,
    /// Contiguous binary tree arena (`2 * n_points - 1` nodes when `n_points > 0`).
    nodes: Vec<GreedyNode>,
    /// Lazy parent, point-slice bounds, depth, and leaf-order arrays for dual-tree / inspection.
    dual_aux: OnceLock<GreedyDualAux>,
}

impl Clone for GreedyTree {
    fn clone(&self) -> Self {
        Self {
            metric: self.metric.clone(),
            layout: self.layout,
            approx: self.approx,
            n_points: self.n_points,
            dim: self.dim,
            height: self.height,
            coords: self.coords.clone(),
            prepared: self.prepared.clone(),
            permutation: self.permutation.clone(),
            nodes: self.nodes.clone(),
            dual_aux: OnceLock::new(),
        }
    }
}

impl GreedyTree {
    /// Builds an exact [`GreedyTree`] from coordinate points and a metric using automatic
    /// algorithm dispatch (`GreedyMethod::Auto`).
    #[cfg(feature = "ndarray")]
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: GreedyMetric,
        start: usize,
    ) -> Result<Self, TreeError> {
        Self::build_with_options(points, metric, start, GreedyBuildOptions::default())
    }

    /// Builds an exact [`GreedyTree`] from a [`FlatMatrix`] without `ndarray`.
    pub fn build_flat(
        points: FlatMatrix<'_>,
        metric: GreedyMetric,
        start: usize,
    ) -> Result<Self, TreeError> {
        Self::build_with_options_flat(points, metric, start, GreedyBuildOptions::default())
    }

    /// Builds a [`GreedyTree`] with explicit builder `method` and `approx` configuration.
    ///
    /// Even when `options.approx > 1.0` builds an $\alpha$-approximate greedy permutation,
    /// every tree ball radius is finalized tightly so `query_knn(..., eps = 0.0)`,
    /// `query_radius`, and dual-tree traversals remain 100% exact.
    #[cfg(feature = "ndarray")]
    pub fn build_with_options(
        points: ArrayView2<'_, f64>,
        metric: GreedyMetric,
        start: usize,
        options: GreedyBuildOptions,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        let coords = collect_rows(points)?;
        Self::build_validated(coords, n_points, dim, metric, start, options)
    }

    /// Builds a [`GreedyTree`] with explicit options from a [`FlatMatrix`] without `ndarray`.
    pub fn build_with_options_flat(
        points: FlatMatrix<'_>,
        metric: GreedyMetric,
        start: usize,
        options: GreedyBuildOptions,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        ensure_all_finite(points.as_slice(), "points")?;
        Self::build_validated(
            points.as_slice().to_vec(),
            n_points,
            dim,
            metric,
            start,
            options,
        )
    }

    fn build_validated(
        coords: Vec<f64>,
        n_points: usize,
        dim: usize,
        metric: GreedyMetric,
        start: usize,
        options: GreedyBuildOptions,
    ) -> Result<Self, TreeError> {
        options.validate()?;
        if matches!(metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::InvalidParameter(
                "use GreedyTree::from_precomputed for precomputed metrics".to_string(),
            ));
        }
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;
        metric.validate_points(&coords, dim)?;
        if n_points == 0 {
            return Ok(Self::empty(metric, dim, options.approx));
        }
        if start >= n_points {
            return Err(TreeError::InvalidParameter(format!(
                "start index {start} out of range for {n_points} points"
            )));
        }
        let prepared = PreparedCoords::build(&metric, &coords, n_points, dim);
        let oracle = MetricEval::from_coords(&coords, &prepared, dim, &metric);
        let tree_opts = GreedyBuildOptions {
            method: options.method,
            approx: options.approx,
            max_points: None,
            min_radius: None,
        };
        let perm = run_permutation(n_points, start, &oracle, tree_opts);
        let mut nodes = build_topology_from_permutation(n_points, &perm);
        let height = finalize_tree_radii(&mut nodes, &oracle);
        Ok(Self {
            metric,
            layout: TreeLayout::Dfs,
            approx: options.approx,
            n_points,
            dim,
            height,
            coords,
            prepared,
            permutation: perm,
            nodes,
            dual_aux: OnceLock::new(),
        })
    }

    /// Builds an exact [`GreedyTree`] over a precomputed finite metric space.
    pub fn from_precomputed(precomputed: Precomputed, start: usize) -> Result<Self, TreeError> {
        Self::from_precomputed_with_options(precomputed, start, GreedyBuildOptions::default())
    }

    /// Builds a [`GreedyTree`] over a precomputed finite metric space with explicit options.
    pub fn from_precomputed_with_options(
        precomputed: Precomputed,
        start: usize,
        options: GreedyBuildOptions,
    ) -> Result<Self, TreeError> {
        options.validate()?;
        let n_points = precomputed.len();
        ensure_u32_capacity(n_points)?;
        if n_points == 0 {
            return Ok(Self::empty(
                GreedyMetric::Precomputed(precomputed),
                0,
                options.approx,
            ));
        }
        if start >= n_points {
            return Err(TreeError::InvalidParameter(format!(
                "start index {start} out of range for {n_points} points"
            )));
        }
        let oracle = MetricEval::Precomputed(&precomputed);
        let tree_opts = GreedyBuildOptions {
            method: options.method,
            approx: options.approx,
            max_points: None,
            min_radius: None,
        };
        let perm = run_permutation(n_points, start, &oracle, tree_opts);
        let mut nodes = build_topology_from_permutation(n_points, &perm);
        let height = finalize_tree_radii(&mut nodes, &oracle);
        Ok(Self {
            metric: GreedyMetric::Precomputed(precomputed),
            layout: TreeLayout::Dfs,
            approx: options.approx,
            n_points,
            dim: 0,
            height,
            coords: Vec::new(),
            prepared: PreparedCoords::None,
            permutation: perm,
            nodes,
            dual_aux: OnceLock::new(),
        })
    }

    fn empty(metric: GreedyMetric, dim: usize, approx: Distance) -> Self {
        Self {
            metric,
            layout: TreeLayout::Dfs,
            approx,
            n_points: 0,
            dim,
            height: 0,
            coords: Vec::new(),
            prepared: PreparedCoords::None,
            permutation: GreedyPermutation {
                order: Vec::new(),
                predecessors: Vec::new(),
                radii: Vec::new(),
            },
            nodes: Vec::new(),
            dual_aux: OnceLock::new(),
        }
    }

    #[inline]
    fn dual_aux(&self) -> &GreedyDualAux {
        if let Some(aux) = self.dual_aux.get() {
            return aux;
        }
        self.init_dual_aux()
    }

    #[cold]
    #[inline(never)]
    fn init_dual_aux(&self) -> &GreedyDualAux {
        self.dual_aux.get_or_init(|| self.compute_dual_aux())
    }

    fn compute_dual_aux(&self) -> GreedyDualAux {
        let n_nodes = self.nodes.len();
        if n_nodes == 0 {
            return GreedyDualAux {
                parent: Vec::new(),
                points_begin: Vec::new(),
                points_end: Vec::new(),
                depth: Vec::new(),
                leaf_order: Vec::new(),
            };
        }
        let mut parent = vec![NULL_NODE; n_nodes];
        let mut points_begin = vec![0u32; n_nodes];
        let mut points_end = vec![0u32; n_nodes];
        let mut depth = vec![0u32; n_nodes];
        let mut leaf_order = Vec::with_capacity(self.n_points);

        let mut stack: Vec<(NodeId, bool)> = Vec::with_capacity(n_nodes.min(128));
        stack.push((0, false));
        while let Some((nid, expanded)) = stack.pop() {
            let node = self.nodes[nid as usize];
            if expanded {
                points_begin[nid as usize] = points_begin[node.left as usize];
                points_end[nid as usize] = points_end[node.right as usize];
                continue;
            }
            if node.is_leaf() {
                let pos = leaf_order.len() as u32;
                leaf_order.push(node.center);
                points_begin[nid as usize] = pos;
                points_end[nid as usize] = pos + 1;
                continue;
            }
            let nd = depth[nid as usize] + 1;
            parent[node.left as usize] = nid;
            parent[node.right as usize] = nid;
            depth[node.left as usize] = nd;
            depth[node.right as usize] = nd;
            stack.push((nid, true));
            stack.push((node.right, false));
            stack.push((node.left, false));
        }

        GreedyDualAux {
            parent,
            points_begin,
            points_end,
            depth,
            leaf_order,
        }
    }

    /// Number of indexed points.
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.n_points
    }

    /// Ambient coordinate dimension (`0` for precomputed metrics).
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of nodes in the binary arena.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Contiguous binary node arena slice.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[GreedyNode] {
        &self.nodes
    }

    /// Maximum depth of the tree.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Approximation factor $\alpha \ge 1.0$ used when constructing the permutation.
    #[must_use]
    pub fn approx(&self) -> Distance {
        self.approx
    }

    /// Current arena memory layout (`Dfs`, `Bfs`, or `Veb`).
    #[must_use]
    pub fn layout(&self) -> TreeLayout {
        self.layout
    }

    /// Flat row-major `(n_points, dim)` coordinate buffer (empty for precomputed metrics).
    #[must_use]
    pub fn coords(&self) -> &[f64] {
        &self.coords
    }

    /// Canonical lowercase metric name.
    #[must_use]
    pub fn metric_name(&self) -> String {
        self.metric.name()
    }

    /// Reference to the underlying [`GreedyPermutation`].
    #[must_use]
    pub fn permutation(&self) -> &GreedyPermutation {
        &self.permutation
    }

    /// Extracts the first `k` points of the greedy permutation (an $r_k$-net).
    #[must_use]
    pub fn prefix_net(&self, k: usize) -> &[PointId] {
        let take = k.min(self.n_points);
        &self.permutation.order[..take]
    }

    /// Extracts the maximal greedy prefix whose insertion radii are all $\ge \text{radius}$.
    #[must_use]
    pub fn net_at_radius(&self, radius: Distance) -> &[PointId] {
        if self.n_points == 0 {
            return &[];
        }
        // `radii[0] == inf`, followed by monotonically non-increasing radii.
        let count = self.permutation.radii.partition_point(|&r| r >= radius);
        &self.permutation.order[..count]
    }

    #[inline]
    fn metric_eval(&self) -> MetricEval<'_> {
        match &self.metric {
            GreedyMetric::Precomputed(pre) => MetricEval::Precomputed(pre),
            _ => MetricEval::from_coords(&self.coords, &self.prepared, self.dim, &self.metric),
        }
    }

    #[inline]
    fn dist_ids(&self, i: PointId, j: PointId) -> Distance {
        self.metric_eval().dist(i, j)
    }

    #[inline]
    fn dist_to_query(&self, id: PointId, query: &[f64]) -> Distance {
        let d = self.dim;
        let a = &self.coords[id as usize * d..(id as usize + 1) * d];
        if matches!(self.metric, GreedyMetric::Euclidean) {
            euclid_dist_sq(a, query).sqrt()
        } else {
            self.metric.coord_distance(a, query)
        }
    }

    /// Reorders the binary node arena in $O(n)$ time (`Dfs`, `Bfs`, or `Veb` layout).
    pub fn compact(&mut self, layout: TreeLayout) {
        self.layout = layout;
        if self.nodes.len() <= 1 {
            return;
        }
        compact_binary_arena(
            &mut self.nodes,
            layout,
            |node| (node.left, node.right),
            |node, old_to_new| {
                if node.left != NULL_NODE {
                    node.left = old_to_new[node.left as usize];
                }
                if node.right != NULL_NODE {
                    node.right = old_to_new[node.right as usize];
                }
            },
        );
        self.dual_aux = OnceLock::new();
    }

    /// Exact (when `eps == 0.0`) or $(1 + \varepsilon)$-approximate $k$-NN via best-first
    /// greedy-tree proximity search (Chubet et al., SOSA 2023).
    #[cfg(feature = "ndarray")]
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: f64,
    ) -> Result<KnnResult, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.query_knn_slice(&q_coords, num_queries, q_dim, k, eps)
    }

    /// Exact or $(1 + \varepsilon)$-approximate $k$-NN over a [`FlatMatrix`] without `ndarray`.
    pub fn query_knn_flat(
        &self,
        queries: FlatMatrix<'_>,
        k: usize,
        eps: f64,
    ) -> Result<KnnResult, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        ensure_all_finite(queries.as_slice(), "points")?;
        self.query_knn_slice(queries.as_slice(), num_queries, q_dim, k, eps)
    }

    fn query_knn_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        q_dim: usize,
        k: usize,
        eps: f64,
    ) -> Result<KnnResult, TreeError> {
        if matches!(self.metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_knn is unsupported on precomputed GreedyTree; use dual_tree_knn"
                    .to_string(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "eps must be finite and >= 0",
                "eps must be finite and >= 0, got {eps}"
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
            return Ok(KnnResult {
                num_queries,
                k: k_eff,
                indices: Vec::new(),
                distances: Vec::new(),
            });
        }

        let approx_factor = 1.0 + eps;
        let inv_approx = 1.0 / approx_factor;
        let use_parent_prune = !matches!(self.metric, GreedyMetric::Euclidean) || self.dim >= 8;
        let eval = self.metric_eval();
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
                sink.reset();
                pq.clear();

                // Every point in a hereditary GreedyTree appears uniquely as either `root.center`
                // or `node.right.center`, so we push each point immediately upon distance evaluation
                // and skip pushing leaf nodes onto the priority queue.
                let root = self.nodes[0];
                let root_cd = eval.dist_prepared_point(root.center, q, p_query);
                sink.push(root_cd, root.center);
                if !root.is_leaf() {
                    let lb = (root_cd - root.radius).max(0.0);
                    if lb * approx_factor <= sink.bound() {
                        pq.push(MinNodeEntry {
                            lb,
                            center_dist: root_cd,
                            node: 0,
                        });
                    }
                }

                while let Some(top) = pq.pop() {
                    let mut bound = sink.bound();
                    if top.lb * approx_factor > bound {
                        break;
                    }
                    let node = self.nodes[top.node as usize];
                    let right = self.nodes[node.right as usize];
                    // Two-sided triangle-inequality filter using cached `parent_dist = d(p, r)`
                    // skips evaluating `d(q, right.center)` for expensive or high-dim metrics
                    // whenever the entire right subtree is provably outside the current k-NN bound.
                    let right_pruned = use_parent_prune
                        && parent_dist_lower_bound(
                            top.center_dist,
                            right.parent_dist,
                            right.radius,
                        ) > bound * inv_approx;
                    if !right_pruned {
                        let rd = eval.dist_prepared_point(right.center, q, p_query);
                        if rd <= bound {
                            sink.push(rd, right.center);
                            bound = sink.bound();
                        }
                        if !right.is_leaf() {
                            let lb_r = (rd - right.radius).max(0.0);
                            if lb_r * approx_factor <= bound {
                                pq.push(MinNodeEntry {
                                    lb: lb_r,
                                    center_dist: rd,
                                    node: node.right,
                                });
                            }
                        }
                    }

                    let left = self.nodes[node.left as usize];
                    if !left.is_leaf() {
                        let lb_l = (top.center_dist - left.radius).max(0.0);
                        if lb_l * approx_factor <= bound {
                            pq.push(MinNodeEntry {
                                lb: lb_l,
                                center_dist: top.center_dist,
                                node: node.left,
                            });
                        }
                    }
                }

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

    /// Exact closed-ball radius search returning a canonical sorted CSR graph.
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

    /// Exact closed-ball radius search over a [`FlatMatrix`] without `ndarray`.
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
        if matches!(self.metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_radius is unsupported on precomputed GreedyTree; use dual_tree_radius"
                    .to_string(),
            ));
        }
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
        self.metric.validate_points(q_coords, q_dim)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        let eval = self.metric_eval();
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
                stack.clear();
                let root = self.nodes[0];
                let root_cd = eval.dist_prepared_point(root.center, q, p_query);
                if root_cd <= radius {
                    hits.push((root_cd, root.center));
                }
                if !root.is_leaf() && root_cd - root.radius <= radius {
                    stack.push((0, root_cd));
                }

                while let Some((nid, cd)) = stack.pop() {
                    let node = self.nodes[nid as usize];
                    let right = self.nodes[node.right as usize];
                    if parent_dist_lower_bound(cd, right.parent_dist, right.radius) <= radius {
                        let rd = eval.dist_prepared_point(right.center, q, p_query);
                        if rd <= radius {
                            hits.push((rd, right.center));
                        }
                        if !right.is_leaf() && rd - right.radius <= radius {
                            stack.push((node.right, rd));
                        }
                    }
                    let left = self.nodes[node.left as usize];
                    if !left.is_leaf() && cd - left.radius <= radius {
                        stack.push((node.left, cd));
                    }
                }
            },
        ))
    }

    /// Counts reference points within closed metric radius `radius` per query row
    /// using whole-ball acceptance without materializing CSR neighbor arrays.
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

    /// Counts reference points within closed metric radius `radius` over a [`FlatMatrix`].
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
        if matches!(self.metric, GreedyMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate count_radius is unsupported on precomputed GreedyTree".to_string(),
            ));
        }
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
        self.metric.validate_points(q_coords, q_dim)?;
        if num_queries == 0 || self.n_points == 0 {
            return Ok(vec![0; num_queries]);
        }

        let eval = self.metric_eval();
        let aux = self.dual_aux();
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
                let mut cnt = 0usize;
                stack.clear();
                let root_cd = eval.dist_prepared_point(self.nodes[0].center, q, p_query);
                stack.push((0, root_cd));
                while let Some((nid, cd)) = stack.pop() {
                    let node = self.nodes[nid as usize];
                    if cd - node.radius > radius {
                        continue;
                    }
                    if cd + node.radius <= radius {
                        cnt += (aux.points_end[nid as usize] - aux.points_begin[nid as usize])
                            as usize;
                        continue;
                    }
                    if node.is_leaf() {
                        if cd <= radius {
                            cnt += 1;
                        }
                        continue;
                    }
                    let right = self.nodes[node.right as usize];
                    if parent_dist_upper_bound(cd, right.parent_dist, right.radius) <= radius {
                        cnt += (aux.points_end[node.right as usize]
                            - aux.points_begin[node.right as usize])
                            as usize;
                    } else if parent_dist_lower_bound(cd, right.parent_dist, right.radius) <= radius
                    {
                        let rd = eval.dist_prepared_point(right.center, q, p_query);
                        if rd - right.radius <= radius {
                            stack.push((node.right, rd));
                        }
                    }
                    if cd - self.nodes[node.left as usize].radius <= radius {
                        stack.push((node.left, cd));
                    }
                }
                cnt
            },
        );
        Ok(counts)
    }

    /// Verifies greedy-permutation monotonicity, predecessor exactness, hereditary centers,
    /// and ball-radius covering invariants across every node.
    pub fn verify_invariants(&self) -> Result<(), TreeError> {
        if self.n_points == 0 {
            return Ok(());
        }
        let n = self.n_points;
        let perm = &self.permutation;
        if perm.order.len() != n || perm.predecessors.len() != n || perm.radii.len() != n {
            return Err(TreeError::InvalidParameter(
                "greedy permutation length mismatch".to_string(),
            ));
        }
        // Check permutation is a bijection and insertion radii are non-increasing.
        let mut seen = vec![false; n];
        for i in 0..n {
            let pid = perm.order[i] as usize;
            if pid >= n || seen[pid] {
                return Err(TreeError::InvalidParameter(
                    "greedy permutation is not a bijection".to_string(),
                ));
            }
            seen[pid] = true;
            if i > 0 {
                let pred = perm.predecessors[i];
                let d_pred = self.dist_ids(perm.order[i], pred);
                if (d_pred - perm.radii[i]).abs() > 1e-10 {
                    return Err(TreeError::InvalidParameter(format!(
                        "predecessor distance mismatch at step {i}: {d_pred} vs {}",
                        perm.radii[i]
                    )));
                }
                if i > 1 && perm.radii[i] > perm.radii[i - 1] + 1e-10 {
                    return Err(TreeError::InvalidParameter(format!(
                        "non-monotone greedy radii at step {i}: {} > {}",
                        perm.radii[i],
                        perm.radii[i - 1]
                    )));
                }
            }
        }
        // Check binary hereditary property and ball covering invariant at every node.
        let aux = self.dual_aux();
        for (nid, node) in self.nodes.iter().enumerate() {
            if !node.is_leaf() {
                let left = self.nodes[node.left as usize];
                if left.center != node.center {
                    return Err(TreeError::InvalidParameter(format!(
                        "hereditary center mismatch at node {nid}"
                    )));
                }
            }
            for &pid in
                &aux.leaf_order[aux.points_begin[nid] as usize..aux.points_end[nid] as usize]
            {
                let d = self.dist_ids(node.center, pid);
                if d > node.radius + 1e-10 {
                    return Err(TreeError::InvalidParameter(format!(
                        "covering ball violated at node {nid}: d={d} > r={}",
                        node.radius
                    )));
                }
            }
        }
        Ok(())
    }

    /// Exports a read-only structural snapshot for visualization.
    #[must_use]
    pub fn structure(&self) -> GreedyTreeStructure {
        let aux = self.dual_aux();
        let n_nodes = self.nodes.len();
        let mut left = Vec::with_capacity(n_nodes);
        let mut right = Vec::with_capacity(n_nodes);
        let mut centers = Vec::with_capacity(n_nodes);
        let mut radii = Vec::with_capacity(n_nodes);
        for node in &self.nodes {
            left.push(node.left);
            right.push(node.right);
            centers.push(node.center);
            radii.push(node.radius);
        }
        GreedyTreeStructure {
            n_points: self.n_points,
            dim: self.dim,
            n_nodes,
            height: self.height,
            left,
            right,
            parent: aux.parent.clone(),
            depth: aux.depth.clone(),
            centers,
            radii,
            permutation: self.permutation.order.clone(),
            predecessors: self.permutation.predecessors.clone(),
            insertion_radii: self.permutation.radii.clone(),
            points: self.coords.clone(),
        }
    }
}

impl MetricTree for GreedyTree {
    fn root(&self) -> NodeId {
        if self.nodes.is_empty() { NULL_NODE } else { 0 }
    }

    fn parent(&self, node: NodeId) -> NodeId {
        self.dual_aux().parent[node as usize]
    }

    fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    fn num_points(&self) -> usize {
        self.n_points
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn is_leaf(&self, node: NodeId) -> bool {
        self.nodes[node as usize].is_leaf()
    }

    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        out.clear();
        let n = self.nodes[node as usize];
        if !n.is_leaf() {
            out.push(n.left);
            out.push(n.right);
        }
    }

    #[inline]
    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = &self.nodes[node as usize];
        if n.is_leaf() {
            return std::slice::from_ref(&n.center);
        }
        let aux = self.dual_aux();
        &aux.leaf_order
            [aux.points_begin[node as usize] as usize..aux.points_end[node as usize] as usize]
    }

    #[inline]
    fn num_descendants(&self, node: NodeId) -> usize {
        if self.nodes[node as usize].is_leaf() {
            return 1;
        }
        let aux = self.dual_aux();
        (aux.points_end[node as usize] - aux.points_begin[node as usize]) as usize
    }

    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.nodes[node as usize].radius
    }

    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        if std::ptr::eq(self, other) {
            return self.dist_ids(self_pt, other_pt);
        }
        if self.prepared.is_active() && other.prepared.is_active() {
            return self.prepared.dist_pair(self_pt, &other.prepared, other_pt);
        }
        match (&self.metric, &other.metric) {
            (GreedyMetric::Precomputed(p), _) => p.distance_ids(self_pt, other_pt),
            (GreedyMetric::Euclidean, _) => {
                let d = self.dim;
                let a = &self.coords[self_pt as usize * d..(self_pt as usize + 1) * d];
                let b = &other.coords[other_pt as usize * d..(other_pt as usize + 1) * d];
                euclid_dist_sq(a, b).sqrt()
            }
            _ => {
                let d = self.dim;
                let a = &self.coords[self_pt as usize * d..(self_pt as usize + 1) * d];
                let b = &other.coords[other_pt as usize * d..(other_pt as usize + 1) * d];
                self.metric.coord_distance(a, b)
            }
        }
    }

    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let qn = self.nodes[self_node as usize];
        let rn = other.nodes[other_node as usize];
        let cd = self.point_distance(qn.center, other, rn.center);
        (cd - qn.radius - rn.radius).max(0.0)
    }

    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        let qn = self.nodes[self_node as usize];
        let rn = other.nodes[other_node as usize];
        self.point_distance(qn.center, other, rn.center) + qn.radius + rn.radius
    }

    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        let n = self.nodes[node as usize];
        (self.dist_to_query(n.center, point) - n.radius).max(0.0)
    }
}

/// Computes an exact greedy permutation (Gonzalez / farthest-point traversal) over coordinates
/// without constructing a [`GreedyTree`].
#[cfg(feature = "ndarray")]
pub fn compute_greedy_permutation(
    points: ArrayView2<'_, f64>,
    metric: GreedyMetric,
    start: usize,
) -> Result<GreedyPermutation, TreeError> {
    compute_greedy_permutation_with_options(points, metric, start, GreedyBuildOptions::default())
}

/// Computes an exact or $\alpha$-approximate greedy permutation over coordinates with
/// configurable `method`, `approx`, `max_points`, and `min_radius` early stopping.
#[cfg(feature = "ndarray")]
pub fn compute_greedy_permutation_with_options(
    points: ArrayView2<'_, f64>,
    metric: GreedyMetric,
    start: usize,
    options: GreedyBuildOptions,
) -> Result<GreedyPermutation, TreeError> {
    options.validate()?;
    if matches!(metric, GreedyMetric::Precomputed(_)) {
        return Err(TreeError::InvalidParameter(
            "use GreedyTree::from_precomputed for precomputed metrics".to_string(),
        ));
    }
    let (n_points, dim) = points.dim();
    if dim == 0 {
        return Err(TreeError::InvalidParameter(
            "points must have at least 1 dimension".to_string(),
        ));
    }
    ensure_u32_capacity(n_points)?;
    let coords = crate::types::borrow_array_view(points)?;
    metric.validate_points(&coords, dim)?;
    if n_points == 0 || options.max_points == Some(0) {
        return Ok(GreedyPermutation {
            order: Vec::new(),
            predecessors: Vec::new(),
            radii: Vec::new(),
        });
    }
    if start >= n_points {
        return Err(TreeError::InvalidParameter(format!(
            "start index {start} out of range for {n_points} points"
        )));
    }
    let prepared = PreparedCoords::build(&metric, &coords, n_points, dim);
    let oracle = MetricEval::from_coords(&coords, &prepared, dim, &metric);
    Ok(run_permutation(n_points, start, &oracle, options))
}

// ---------------------------------------------------------------------------
// Fast Metric Evaluation (Euclidean specialized + general fallback, 0 WASM bloat)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum MetricEval<'a> {
    Euclidean {
        coords: &'a [f64],
        dim: usize,
    },
    Prepared {
        prepared: &'a PreparedCoords,
        #[cfg(feature = "parallel")]
        dim: usize,
    },
    General {
        coords: &'a [f64],
        dim: usize,
        metric: &'a GreedyMetric,
    },
    Precomputed(&'a Precomputed),
}

impl<'a> MetricEval<'a> {
    #[inline]
    fn from_coords(
        coords: &'a [f64],
        prepared: &'a PreparedCoords,
        dim: usize,
        metric: &'a GreedyMetric,
    ) -> Self {
        if matches!(metric, GreedyMetric::Euclidean) {
            Self::Euclidean { coords, dim }
        } else if prepared.is_active() {
            Self::Prepared {
                prepared,
                #[cfg(feature = "parallel")]
                dim,
            }
        } else {
            Self::General {
                coords,
                dim,
                metric,
            }
        }
    }

    #[inline]
    fn is_euclidean(&self) -> bool {
        matches!(self, Self::Euclidean { .. })
    }

    #[cfg(feature = "parallel")]
    #[inline]
    fn work_dim(&self) -> usize {
        match *self {
            Self::Euclidean { dim, .. }
            | Self::Prepared { dim, .. }
            | Self::General { dim, .. } => dim.max(1),
            Self::Precomputed(_) => 1,
        }
    }

    #[inline]
    fn dist_sq_euclid(&self, i: PointId, j: PointId) -> Distance {
        if let Self::Euclidean { coords, dim } = *self {
            let a = &coords[i as usize * dim..(i as usize + 1) * dim];
            let b = &coords[j as usize * dim..(j as usize + 1) * dim];
            euclid_dist_sq(a, b)
        } else {
            self.dist(i, j)
        }
    }

    #[inline]
    fn dist(&self, i: PointId, j: PointId) -> Distance {
        if i == j {
            return 0.0;
        }
        match *self {
            Self::Euclidean { coords, dim } => {
                let a = &coords[i as usize * dim..(i as usize + 1) * dim];
                let b = &coords[j as usize * dim..(j as usize + 1) * dim];
                euclid_dist_sq(a, b).sqrt()
            }
            Self::Prepared { prepared, .. } => prepared.dist_pair(i, prepared, j),
            Self::General {
                coords,
                dim,
                metric,
            } => {
                let a = &coords[i as usize * dim..(i as usize + 1) * dim];
                let b = &coords[j as usize * dim..(j as usize + 1) * dim];
                metric.coord_distance(a, b)
            }
            Self::Precomputed(pre) => pre.distance_ids(i, j),
        }
    }

    #[inline]
    fn dist_prepared_point(&self, id: PointId, query: &[f64], pq: &PreparedQuery) -> Distance {
        match *self {
            Self::Euclidean { coords, dim } => {
                let a = &coords[id as usize * dim..(id as usize + 1) * dim];
                euclid_dist_sq(a, query).sqrt()
            }
            Self::Prepared { prepared, .. } => prepared.dist_prepared_query(id, pq),
            Self::General {
                coords,
                dim,
                metric,
            } => {
                let a = &coords[id as usize * dim..(id as usize + 1) * dim];
                metric.coord_distance(a, query)
            }
            Self::Precomputed(_) => 0.0,
        }
    }
}

#[inline]
fn euclid_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    euclid_dist_sq_unrolled(a, b)
}

// ---------------------------------------------------------------------------
// Top-Level Builder Dispatch
// ---------------------------------------------------------------------------

fn run_permutation(
    n: usize,
    start: usize,
    oracle: &MetricEval<'_>,
    options: GreedyBuildOptions,
) -> GreedyPermutation {
    let limit = options.max_points.map_or(n, |mp| mp.min(n));
    if limit == 0 || n == 0 {
        return GreedyPermutation {
            order: Vec::new(),
            predecessors: Vec::new(),
            radii: Vec::new(),
        };
    }
    if limit == 1 || n == 1 {
        return GreedyPermutation {
            order: vec![start as PointId],
            predecessors: vec![u32::MAX],
            radii: vec![f64::INFINITY],
        };
    }

    let pts: Vec<PointId> = (0..n as PointId).collect();
    let method = match options.method {
        GreedyMethod::Auto => {
            if n <= 256 || limit <= 256 || limit * 4 <= n {
                GreedyMethod::Gonzalez
            } else {
                GreedyMethod::Clarkson
            }
        }
        explicit => explicit,
    };

    match method {
        GreedyMethod::Gonzalez => {
            run_gonzalez_subset(&pts, start, oracle, limit, options.min_radius)
        }
        GreedyMethod::Clarkson => run_clarkson_subset(
            &pts,
            start,
            oracle,
            options.approx,
            limit,
            options.min_radius,
        ),
        GreedyMethod::Fvm => {
            let mut perm = run_fvm_permutation(&pts, start, oracle, options.approx);
            truncate_permutation(&mut perm, limit, options.min_radius);
            perm
        }
        GreedyMethod::Auto => unreachable!(),
    }
}

fn truncate_permutation(perm: &mut GreedyPermutation, limit: usize, min_radius: Option<Distance>) {
    let mut keep = perm.order.len().min(limit);
    if let Some(mr) = min_radius {
        let stop = perm.radii[..keep].partition_point(|&r| r >= mr);
        keep = keep.min(stop.max(1));
    }
    perm.order.truncate(keep);
    perm.predecessors.truncate(keep);
    perm.radii.truncate(keep);
}

// ---------------------------------------------------------------------------
// Builder 1: Flat Vectorized Gonzalez (Exact, Parallel-Capable, Early-Stopping)
// ---------------------------------------------------------------------------

fn run_gonzalez_subset(
    pts: &[PointId],
    start_pos: usize,
    oracle: &MetricEval<'_>,
    limit: usize,
    min_radius: Option<Distance>,
) -> GreedyPermutation {
    let m = pts.len();
    let limit = limit.min(m);
    let p0 = pts[start_pos];
    let mut order = Vec::with_capacity(limit);
    let mut predecessors = Vec::with_capacity(limit);
    let mut radii = Vec::with_capacity(limit);
    order.push(p0);
    predecessors.push(u32::MAX);
    radii.push(f64::INFINITY);

    if limit <= 1 || m <= 1 {
        return GreedyPermutation {
            order,
            predecessors,
            radii,
        };
    }

    let use_sq = oracle.is_euclidean();
    let mut rem_pts = Vec::with_capacity(m - 1);
    let mut rem_dist = Vec::with_capacity(m - 1);
    let mut rem_pred = vec![p0; m - 1];
    for (idx, &pid) in pts.iter().enumerate() {
        if idx != start_pos {
            rem_pts.push(pid);
            let d = if use_sq {
                oracle.dist_sq_euclid(p0, pid)
            } else {
                oracle.dist(p0, pid)
            };
            rem_dist.push(d);
        }
    }

    gonzalez_continue(
        oracle,
        use_sq,
        limit,
        min_radius,
        &mut order,
        &mut predecessors,
        &mut radii,
        &mut rem_pts,
        &mut rem_dist,
        &mut rem_pred,
    );

    GreedyPermutation {
        order,
        predecessors,
        radii,
    }
}

#[allow(clippy::too_many_arguments)]
fn gonzalez_continue(
    oracle: &MetricEval<'_>,
    use_sq: bool,
    limit: usize,
    min_radius: Option<Distance>,
    order: &mut Vec<PointId>,
    predecessors: &mut Vec<PointId>,
    radii: &mut Vec<Distance>,
    rem_pts: &mut Vec<PointId>,
    rem_dist: &mut Vec<Distance>,
    rem_pred: &mut Vec<PointId>,
) {
    if rem_pts.is_empty() || order.len() >= limit {
        return;
    }

    // Locate initial argmax across remaining points.
    let mut best_idx = 0usize;
    let mut best_d = rem_dist[0];
    let mut best_pid = rem_pts[0];
    for j in 1..rem_pts.len() {
        let d = rem_dist[j];
        let pid = rem_pts[j];
        if d > best_d || (d == best_d && pid < best_pid) {
            best_d = d;
            best_pid = pid;
            best_idx = j;
        }
    }

    while order.len() < limit && !rem_pts.is_empty() {
        let ins_rad = if use_sq { best_d.sqrt() } else { best_d };
        if let Some(mr) = min_radius
            && ins_rad < mr
        {
            break;
        }
        let new_pt = rem_pts.swap_remove(best_idx);
        let _ = rem_dist.swap_remove(best_idx);
        let pred_pt = rem_pred.swap_remove(best_idx);
        order.push(new_pt);
        predecessors.push(pred_pt);
        radii.push(ins_rad);

        if order.len() >= limit || rem_pts.is_empty() {
            break;
        }

        // Combined distance update + next argmax scan (parallelized on large remaining sets).
        let (next_idx, next_d, _next_pid) =
            gonzalez_update_and_argmax(oracle, use_sq, new_pt, rem_pts, rem_dist, rem_pred);
        best_idx = next_idx;
        best_d = next_d;
    }
}

fn gonzalez_update_and_argmax(
    oracle: &MetricEval<'_>,
    use_sq: bool,
    new_pt: PointId,
    rem_pts: &[PointId],
    rem_dist: &mut [Distance],
    rem_pred: &mut [PointId],
) -> (usize, Distance, PointId) {
    #[cfg(feature = "parallel")]
    if rem_pts.len() >= 16_384
        && rem_pts.len() * oracle.work_dim() >= 524_288
        && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        const CHUNK: usize = 512;
        return rem_pts
            .par_chunks(CHUNK)
            .zip(rem_dist.par_chunks_mut(CHUNK))
            .zip(rem_pred.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(ci, ((p_ch, d_ch), pr_ch))| {
                let base = ci * CHUNK;
                let mut local_idx = base;
                let mut local_d = -1.0_f64;
                let mut local_pid = u32::MAX;
                for j in 0..p_ch.len() {
                    let pid = p_ch[j];
                    let d_new = if use_sq {
                        oracle.dist_sq_euclid(new_pt, pid)
                    } else {
                        oracle.dist(new_pt, pid)
                    };
                    let cur = if d_new < d_ch[j] {
                        d_ch[j] = d_new;
                        pr_ch[j] = new_pt;
                        d_new
                    } else {
                        d_ch[j]
                    };
                    if cur > local_d || (cur == local_d && pid < local_pid) {
                        local_d = cur;
                        local_pid = pid;
                        local_idx = base + j;
                    }
                }
                (local_idx, local_d, local_pid)
            })
            .reduce(
                || (0, -1.0_f64, u32::MAX),
                |a, b| {
                    if b.1 > a.1 || (b.1 == a.1 && b.2 < a.2) {
                        b
                    } else {
                        a
                    }
                },
            );
    }

    let mut best_idx = 0usize;
    let mut best_d = -1.0_f64;
    let mut best_pid = u32::MAX;
    for j in 0..rem_pts.len() {
        let pid = rem_pts[j];
        let d_new = if use_sq {
            oracle.dist_sq_euclid(new_pt, pid)
        } else {
            oracle.dist(new_pt, pid)
        };
        let cur = if d_new < rem_dist[j] {
            rem_dist[j] = d_new;
            rem_pred[j] = new_pt;
            d_new
        } else {
            rem_dist[j]
        };
        if cur > best_d || (cur == best_d && pid < best_pid) {
            best_d = cur;
            best_pid = pid;
            best_idx = j;
        }
    }
    (best_idx, best_d, best_pid)
}

// ---------------------------------------------------------------------------
// Indexed Binary Max-Heap for Active Cells (Zero Stale Entries, O(log n) Update)
// ---------------------------------------------------------------------------

struct IndexedCellHeap {
    heap: Vec<u32>,
    pos: Vec<u32>,
}

impl IndexedCellHeap {
    fn with_capacity(cap: usize) -> Self {
        Self {
            heap: Vec::with_capacity(cap),
            pos: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn register_cell(&mut self) {
        self.pos.push(NULL_NODE);
    }

    #[inline]
    fn higher(a: u32, b: u32, radii: &[Distance], furthest_pts: &[PointId]) -> bool {
        let ra = radii[a as usize];
        let rb = radii[b as usize];
        match ra.total_cmp(&rb) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => {
                let fa = furthest_pts[a as usize];
                let fb = furthest_pts[b as usize];
                fa < fb || (fa == fb && a < b)
            }
        }
    }

    #[inline]
    fn swap_slots(&mut self, i: usize, j: usize) {
        self.heap.swap(i, j);
        let ci = self.heap[i] as usize;
        let cj = self.heap[j] as usize;
        self.pos[ci] = i as u32;
        self.pos[cj] = j as u32;
    }

    fn sift_up(&mut self, mut i: usize, radii: &[Distance], furthest_pts: &[PointId]) {
        while i > 0 {
            let p = (i - 1) >> 1;
            if Self::higher(self.heap[i], self.heap[p], radii, furthest_pts) {
                self.swap_slots(i, p);
                i = p;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut i: usize, radii: &[Distance], furthest_pts: &[PointId]) {
        let len = self.heap.len();
        loop {
            let l = (i << 1) + 1;
            if l >= len {
                break;
            }
            let r = l + 1;
            let best = if r < len && Self::higher(self.heap[r], self.heap[l], radii, furthest_pts) {
                r
            } else {
                l
            };
            if Self::higher(self.heap[best], self.heap[i], radii, furthest_pts) {
                self.swap_slots(i, best);
                i = best;
            } else {
                break;
            }
        }
    }

    fn update(&mut self, cell: usize, radii: &[Distance], furthest_pts: &[PointId]) {
        let non_empty = radii[cell] >= 0.0;
        let cur_pos = self.pos[cell];
        if !non_empty {
            if cur_pos != NULL_NODE {
                let idx = cur_pos as usize;
                let last = self.heap.len() - 1;
                self.pos[cell] = NULL_NODE;
                if idx == last {
                    self.heap.pop();
                } else {
                    let moved = self.heap.pop().expect("non-empty heap");
                    self.heap[idx] = moved;
                    self.pos[moved as usize] = idx as u32;
                    self.sift_up(idx, radii, furthest_pts);
                    self.sift_down(self.pos[moved as usize] as usize, radii, furthest_pts);
                }
            }
            return;
        }
        if cur_pos == NULL_NODE {
            let idx = self.heap.len();
            self.heap.push(cell as u32);
            self.pos[cell] = idx as u32;
            self.sift_up(idx, radii, furthest_pts);
        } else {
            let idx = cur_pos as usize;
            self.sift_up(idx, radii, furthest_pts);
            self.sift_down(self.pos[cell] as usize, radii, furthest_pts);
        }
    }

    fn pop_max(&mut self, radii: &[Distance], furthest_pts: &[PointId]) -> Option<usize> {
        if self.heap.is_empty() {
            return None;
        }
        let top = self.heap[0] as usize;
        self.pos[top] = NULL_NODE;
        let last = self.heap.pop().expect("non-empty heap");
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.pos[last as usize] = 0;
            self.sift_down(0, radii, furthest_pts);
        }
        Some(top)
    }
}

#[inline]
fn is_neighbor_edge(dist: Distance, r_u: Distance, r_v: Distance, nbr_c: Distance) -> bool {
    r_u >= 0.0 && r_v >= 0.0 && dist <= (r_u + r_v + nbr_c * r_u.max(r_v)) * TRI_TOL + 1e-15
}

#[inline]
fn remove_adj_entry(adj: &mut Vec<(u32, Distance)>, target: u32) {
    if let Some(pos) = adj.iter().position(|&(v, _)| v == target) {
        adj.swap_remove(pos);
    }
}

/// Prunes stale edges incident to cell `u`, returning the number of directed edges removed.
/// When `cell_radius[u] < 0.0` (cell is permanently empty), frees `adj[u]` immediately.
fn prune_cell_neighbors(
    u: usize,
    cell_radius: &[Distance],
    nbr_c: Distance,
    adj: &mut [Vec<(u32, Distance)>],
) -> usize {
    let ru = cell_radius[u];
    if ru < 0.0 {
        let edges = std::mem::take(&mut adj[u]);
        let mut removed = 0usize;
        for (v, _) in edges {
            remove_adj_entry(&mut adj[v as usize], u as u32);
            removed += 2;
        }
        return removed;
    }
    let mut removed = 0usize;
    let mut i = 0usize;
    while i < adj[u].len() {
        let (v, d_uv) = adj[u][i];
        if is_neighbor_edge(d_uv, ru, cell_radius[v as usize], nbr_c) {
            i += 1;
        } else {
            adj[u].swap_remove(i);
            remove_adj_entry(&mut adj[v as usize], u as u32);
            removed += 2;
        }
    }
    removed
}

// ---------------------------------------------------------------------------
// Builder 2: Flat Arena Clarkson Neighbor Graph (Intrusive Lists + 2-Level Pruning)
// ---------------------------------------------------------------------------

fn run_clarkson_subset(
    pts: &[PointId],
    start_pos: usize,
    oracle: &MetricEval<'_>,
    approx: Distance,
    limit: usize,
    min_radius: Option<Distance>,
) -> GreedyPermutation {
    let m = pts.len();
    let limit = limit.min(m);
    let p0 = pts[start_pos];

    let mut order = Vec::with_capacity(limit);
    let mut predecessors = Vec::with_capacity(limit);
    let mut radii = Vec::with_capacity(limit);
    order.push(p0);
    predecessors.push(u32::MAX);
    radii.push(f64::INFINITY);

    if limit <= 1 || m <= 1 {
        return GreedyPermutation {
            order,
            predecessors,
            radii,
        };
    }

    let alpha = 1.0 / approx;
    let skip_denom = (1.0 + alpha) * TRI_TOL;

    // Intrusive per-point arrays indexed by local position `0..m` (16m bytes total, zero per-cell Vecs).
    let mut next_pt = vec![NULL_NODE; m];
    let mut pt_dist = vec![0.0_f64; m];

    // Per-cell metadata (at most `limit` active cells).
    let mut cell_center: Vec<PointId> = Vec::with_capacity(limit);
    let mut cell_head: Vec<u32> = Vec::with_capacity(limit);
    let mut cell_radius: Vec<Distance> = Vec::with_capacity(limit);
    let mut cell_furthest_local: Vec<u32> = Vec::with_capacity(limit);
    let mut cell_furthest_pid: Vec<PointId> = Vec::with_capacity(limit);
    let mut adj: Vec<Vec<(u32, Distance)>> = Vec::with_capacity(limit);
    let mut heap = IndexedCellHeap::with_capacity(limit);

    // Initialize cell 0 owning all points except `start_pos`.
    let mut head0 = NULL_NODE;
    let mut max_d0 = -1.0_f64;
    let mut fur_loc0 = NULL_NODE;
    let mut fur_pid0 = u32::MAX;
    for loc in (0..m).rev() {
        if loc == start_pos {
            continue;
        }
        let pid = pts[loc];
        let d = oracle.dist(p0, pid);
        pt_dist[loc] = d;
        next_pt[loc] = head0;
        head0 = loc as u32;
        if d > max_d0 || (d == max_d0 && pid < fur_pid0) {
            max_d0 = d;
            fur_loc0 = loc as u32;
            fur_pid0 = pid;
        }
    }
    cell_center.push(p0);
    cell_head.push(head0);
    cell_radius.push(max_d0);
    cell_furthest_local.push(fur_loc0);
    cell_furthest_pid.push(fur_pid0);
    adj.push(Vec::new());
    heap.register_cell();
    heap.update(0, &cell_radius, &cell_furthest_pid);

    // Reusable scratch buffers for neighbor discovery & pruning (zero per-step allocations).
    let mut seen_stamp: Vec<u32> = Vec::with_capacity(limit);
    seen_stamp.push(0);
    let mut stamp: u32 = 0;
    let mut parent_nbrs: Vec<(u32, Distance)> = Vec::with_capacity(64);
    let mut touched_cells: Vec<(u32, Distance)> = Vec::with_capacity(64);
    let mut two_hop: Vec<u32> = Vec::with_capacity(128);
    let mut total_adj_edges: usize = 0;
    let adj_edge_budget = m.max(2048).saturating_mul(48);

    while order.len() < limit {
        let Some(parent_cell) = heap.pop_max(&cell_radius, &cell_furthest_pid) else {
            break;
        };
        let ins_rad = cell_radius[parent_cell];
        if let Some(mr) = min_radius
            && ins_rad < mr
        {
            break;
        }

        let pred_pt = cell_center[parent_cell];
        let new_loc = cell_furthest_local[parent_cell];
        let new_pt = pts[new_loc as usize];

        // Fast path when max remaining radius is 0.0: all remaining points are exact duplicates.
        if ins_rad == 0.0 {
            order.push(new_pt);
            predecessors.push(pred_pt);
            radii.push(0.0);
            // Drain remaining points in `parent_cell` (skipping `new_loc`) and all other non-empty cells.
            let mut c_cur = cell_head[parent_cell];
            while c_cur != NULL_NODE && order.len() < limit {
                let nxt = next_pt[c_cur as usize];
                if c_cur != new_loc {
                    order.push(pts[c_cur as usize]);
                    predecessors.push(pred_pt);
                    radii.push(0.0);
                }
                c_cur = nxt;
            }
            cell_head[parent_cell] = NULL_NODE;
            while order.len() < limit {
                let Some(cid) = heap.pop_max(&cell_radius, &cell_furthest_pid) else {
                    break;
                };
                let c_center = cell_center[cid];
                let mut cur = cell_head[cid];
                while cur != NULL_NODE && order.len() < limit {
                    let nxt = next_pt[cur as usize];
                    order.push(pts[cur as usize]);
                    predecessors.push(c_center);
                    radii.push(0.0);
                    cur = nxt;
                }
                cell_head[cid] = NULL_NODE;
            }
            break;
        }

        // Adaptive high-intrinsic-dimension handoff: if the neighbor graph saturates or exceeds
        // the linear edge budget, drop Clarkson's adjacency graph FIRST, drain remaining points,
        // and continue seamlessly in flat vectorized Gonzalez.
        let active_cells = cell_center.len();
        let graph_saturated = (adj[parent_cell].len() > 256
            && adj[parent_cell].len() * 8 > active_cells)
            || total_adj_edges > adj_edge_budget;
        if graph_saturated && m - order.len() > 128 {
            drop(adj);
            drop(heap);
            drop(seen_stamp);
            drop(parent_nbrs);
            drop(touched_cells);
            drop(two_hop);
            drop(cell_radius);
            drop(cell_furthest_local);
            drop(cell_furthest_pid);

            let use_sq = oracle.is_euclidean();
            let rem_cap = m - order.len();
            let mut rem_pts = Vec::with_capacity(rem_cap);
            let mut rem_dist = Vec::with_capacity(rem_cap);
            let mut rem_pred = Vec::with_capacity(rem_cap);
            for cid in 0..active_cells {
                let c_center = cell_center[cid];
                let mut cur = cell_head[cid];
                while cur != NULL_NODE {
                    let nxt = next_pt[cur as usize];
                    let pid = pts[cur as usize];
                    rem_pts.push(pid);
                    let d = pt_dist[cur as usize];
                    rem_dist.push(if use_sq { d * d } else { d });
                    rem_pred.push(c_center);
                    cur = nxt;
                }
            }
            drop(cell_center);
            drop(cell_head);
            drop(next_pt);
            drop(pt_dist);

            gonzalez_continue(
                oracle,
                use_sq,
                limit,
                min_radius,
                &mut order,
                &mut predecessors,
                &mut radii,
                &mut rem_pts,
                &mut rem_dist,
                &mut rem_pred,
            );
            return GreedyPermutation {
                order,
                predecessors,
                radii,
            };
        }

        order.push(new_pt);
        predecessors.push(pred_pt);
        radii.push(ins_rad);

        if order.len() >= limit {
            break;
        }

        // Allocate `new_cell` centered at `new_pt`.
        let new_cell = cell_center.len();
        cell_center.push(new_pt);
        cell_head.push(NULL_NODE);
        cell_radius.push(-1.0);
        cell_furthest_local.push(NULL_NODE);
        cell_furthest_pid.push(u32::MAX);
        adj.push(Vec::new());
        seen_stamp.push(0);
        heap.register_cell();

        let mut new_max_d = -1.0_f64;
        let mut new_fur_loc = NULL_NODE;
        let mut new_fur_pid = u32::MAX;

        // Step 1a: Unlink `new_loc` and rebalance `parent_cell` in a single pass.
        unlink_ball(&mut cell_head[parent_cell], &mut next_pt, new_loc);
        {
            let (p_max_d, p_fur_loc, p_fur_pid, _) = rebalance_point_cell(
                new_cell,
                new_pt,
                parent_cell,
                ins_rad,
                alpha,
                skip_denom,
                oracle,
                pts,
                &mut cell_head,
                &mut next_pt,
                &mut pt_dist,
                &mut new_max_d,
                &mut new_fur_loc,
                &mut new_fur_pid,
            );
            cell_radius[parent_cell] = p_max_d;
            cell_furthest_local[parent_cell] = p_fur_loc;
            cell_furthest_pid[parent_cell] = p_fur_pid;
        }

        // Snapshot `parent_cell`'s 1-hop neighbors BEFORE any pruning.
        parent_nbrs.clear();
        parent_nbrs.extend_from_slice(&adj[parent_cell]);
        touched_cells.clear();
        touched_cells.push((parent_cell as u32, ins_rad));

        // Step 1b: Rebalance `new_cell` against every 1-hop neighbor `b` of `parent_cell`.
        for &(b_u32, d_pb) in &parent_nbrs {
            let b = b_u32 as usize;
            let rb = cell_radius[b];
            if rb < 0.0 || (d_pb - ins_rad).abs() > rb * skip_denom {
                continue;
            }
            let d_ab = oracle.dist(new_pt, cell_center[b]);
            // Cell-level triangle-inequality skip: d(a, b) > (1 + alpha) * r_b => no point can move.
            if d_ab > rb * skip_denom {
                continue;
            }
            let (b_max_d, b_fur_loc, b_fur_pid, moved_any) = rebalance_point_cell(
                new_cell,
                new_pt,
                b,
                d_ab,
                alpha,
                skip_denom,
                oracle,
                pts,
                &mut cell_head,
                &mut next_pt,
                &mut pt_dist,
                &mut new_max_d,
                &mut new_fur_loc,
                &mut new_fur_pid,
            );
            if moved_any {
                cell_radius[b] = b_max_d;
                cell_furthest_local[b] = b_fur_loc;
                cell_furthest_pid[b] = b_fur_pid;
                heap.update(b, &cell_radius, &cell_furthest_pid);
                touched_cells.push((b_u32, d_ab));
            }
        }

        cell_radius[new_cell] = new_max_d;
        cell_furthest_local[new_cell] = new_fur_loc;
        cell_furthest_pid[new_cell] = new_fur_pid;

        // Steps 2–4: Discover neighbors of `new_cell`, prune stale edges, and update heap.
        discover_and_prune_neighbors(
            new_cell,
            new_pt,
            new_max_d,
            alpha,
            oracle,
            &cell_center,
            &cell_radius,
            &touched_cells,
            &mut seen_stamp,
            &mut stamp,
            &mut two_hop,
            &mut adj,
            &mut total_adj_edges,
        );
        heap.update(parent_cell, &cell_radius, &cell_furthest_pid);
        heap.update(new_cell, &cell_radius, &cell_furthest_pid);
    }

    GreedyPermutation {
        order,
        predecessors,
        radii,
    }
}

// ---------------------------------------------------------------------------
// Builder 3: Divide-and-Conquer Finite Voronoi Method (Spread-Independent & Parallel)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MergeNode {
    center: PointId,
    /// Sound triangle-inequality covering radius `max(left.radius, d(center, right.center) + right.radius)`.
    radius: Distance,
    left: u32,
    right: u32,
}

impl MergeNode {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }
}

fn build_merge_subtree(
    pts: &[PointId],
    perm: &GreedyPermutation,
    oracle: &MetricEval<'_>,
) -> Vec<MergeNode> {
    let m = pts.len();
    if m == 0 {
        return Vec::new();
    }
    let mut nodes = Vec::with_capacity(2 * m - 1);
    let mut leaf_of_local = vec![NULL_NODE; m];

    let base_pid = pts[0];
    let p0 = perm.order[0];
    let loc0 = (p0 - base_pid) as usize;
    nodes.push(MergeNode {
        center: p0,
        radius: 0.0,
        left: NULL_NODE,
        right: NULL_NODE,
    });
    leaf_of_local[loc0] = 0;

    for i in 1..m {
        let new_pt = perm.order[i];
        let pred_pt = perm.predecessors[i];
        let pred_loc = (pred_pt - base_pid) as usize;
        let new_loc = (new_pt - base_pid) as usize;
        let parent_leaf = leaf_of_local[pred_loc];
        let left_id = nodes.len() as u32;
        let right_id = left_id + 1;
        nodes[parent_leaf as usize].left = left_id;
        nodes[parent_leaf as usize].right = right_id;
        nodes.push(MergeNode {
            center: pred_pt,
            radius: 0.0,
            left: NULL_NODE,
            right: NULL_NODE,
        });
        nodes.push(MergeNode {
            center: new_pt,
            radius: 0.0,
            left: NULL_NODE,
            right: NULL_NODE,
        });
        leaf_of_local[pred_loc] = left_id;
        leaf_of_local[new_loc] = right_id;
    }

    // Bottom-up O(1)-per-node triangle-inequality covering radii:
    // Because children are always appended after their parent, reverse index order is a valid postorder!
    for idx in (0..nodes.len()).rev() {
        let node = nodes[idx];
        if !node.is_leaf() {
            let l = nodes[node.left as usize];
            let r = nodes[node.right as usize];
            let d_cr = oracle.dist(node.center, r.center);
            nodes[idx].radius = l.radius.max(d_cr + r.radius);
        }
    }
    nodes
}

fn run_fvm_permutation(
    pts: &[PointId],
    start_pos: usize,
    oracle: &MetricEval<'_>,
    approx: Distance,
) -> GreedyPermutation {
    let m = pts.len();
    if m <= FVM_BASE_SIZE {
        return run_clarkson_subset(pts, start_pos, oracle, approx, m, None);
    }
    let start_pid = pts[start_pos];
    let mid = m / 2;
    let (left_pts, right_pts) = pts.split_at(mid);
    let start_in_left = start_pos < mid;

    let (t1, t2) = {
        #[cfg(feature = "parallel")]
        if m >= 1024 && rayon::current_num_threads() > 1 {
            let left_start = if start_in_left { start_pos } else { 0 };
            let right_start = if start_in_left { 0 } else { start_pos - mid };
            rayon::join(
                || fvm_build_subtree(left_pts, left_start, oracle, approx),
                || fvm_build_subtree(right_pts, right_start, oracle, approx),
            )
        } else {
            let left_start = if start_in_left { start_pos } else { 0 };
            let right_start = if start_in_left { 0 } else { start_pos - mid };
            (
                fvm_build_subtree(left_pts, left_start, oracle, approx),
                fvm_build_subtree(right_pts, right_start, oracle, approx),
            )
        }
        #[cfg(not(feature = "parallel"))]
        {
            let left_start = if start_in_left { start_pos } else { 0 };
            let right_start = if start_in_left { 0 } else { start_pos - mid };
            (
                fvm_build_subtree(left_pts, left_start, oracle, approx),
                fvm_build_subtree(right_pts, right_start, oracle, approx),
            )
        }
    };

    if start_in_left {
        debug_assert_eq!(t1[0].center, start_pid);
        merge_subtrees(&t1, &t2, oracle, approx)
    } else {
        debug_assert_eq!(t2[0].center, start_pid);
        merge_subtrees(&t2, &t1, oracle, approx)
    }
}

fn fvm_build_subtree(
    pts: &[PointId],
    start_pos: usize,
    oracle: &MetricEval<'_>,
    approx: Distance,
) -> Vec<MergeNode> {
    let m = pts.len();
    if m <= FVM_BASE_SIZE {
        let perm = if m <= 64 {
            run_gonzalez_subset(pts, start_pos, oracle, m, None)
        } else {
            run_clarkson_subset(pts, start_pos, oracle, approx, m, None)
        };
        return build_merge_subtree(pts, &perm, oracle);
    }
    let mid = m / 2;
    let (left_pts, right_pts) = pts.split_at(mid);
    let start_in_left = start_pos < mid;
    let left_start = if start_in_left { start_pos } else { 0 };
    let right_start = if start_in_left { 0 } else { start_pos - mid };

    let (t1, t2) = {
        #[cfg(feature = "parallel")]
        if m >= 1024 && rayon::current_num_threads() > 1 {
            rayon::join(
                || fvm_build_subtree(left_pts, left_start, oracle, approx),
                || fvm_build_subtree(right_pts, right_start, oracle, approx),
            )
        } else {
            (
                fvm_build_subtree(left_pts, left_start, oracle, approx),
                fvm_build_subtree(right_pts, right_start, oracle, approx),
            )
        }
        #[cfg(not(feature = "parallel"))]
        {
            (
                fvm_build_subtree(left_pts, left_start, oracle, approx),
                fvm_build_subtree(right_pts, right_start, oracle, approx),
            )
        }
    };

    let perm = if start_in_left {
        merge_subtrees(&t1, &t2, oracle, approx)
    } else {
        merge_subtrees(&t2, &t1, oracle, approx)
    };
    build_merge_subtree(pts, &perm, oracle)
}

/// Merges two hereditary ball trees `t1` and `t2` (starting from `t1[0].center`) into a
/// single exact (`approx == 1.0`) or $\alpha$-approximate greedy permutation in
/// $2^{O(\text{ddim})} (n_1 + n_2)$ time via Clarkson's Neighbor Graph over subtree balls.
fn merge_subtrees(
    t1: &[MergeNode],
    t2: &[MergeNode],
    oracle: &MetricEval<'_>,
    approx: Distance,
) -> GreedyPermutation {
    let n1 = t1.len().div_ceil(2);
    let n2 = t2.len().div_ceil(2);
    let total = n1 + n2;
    let offset2 = t1.len() as u32;
    let total_balls = t1.len() + t2.len();

    let ball_node = |bid: u32| -> MergeNode {
        if bid < offset2 {
            t1[bid as usize]
        } else {
            t2[(bid - offset2) as usize]
        }
    };
    let ball_children = |bid: u32| -> (u32, u32) {
        if bid < offset2 {
            let n = t1[bid as usize];
            (n.left, n.right)
        } else {
            let n = t2[(bid - offset2) as usize];
            (n.left + offset2, n.right + offset2)
        }
    };

    let p0 = t1[0].center;
    let mut order = Vec::with_capacity(total);
    let mut predecessors = Vec::with_capacity(total);
    let mut radii = Vec::with_capacity(total);
    order.push(p0);
    predecessors.push(u32::MAX);
    radii.push(f64::INFINITY);

    if total <= 1 {
        return GreedyPermutation {
            order,
            predecessors,
            radii,
        };
    }

    let alpha = 1.0 / approx;
    let skip_denom = (1.0 + alpha) * TRI_TOL;

    // Intrusive flat lists over ball IDs `0..total_balls`.
    let mut next_ball = vec![NULL_NODE; total_balls];
    let mut ball_dist = vec![0.0_f64; total_balls];

    let mut cell_center: Vec<PointId> = Vec::with_capacity(total);
    let mut cell_head: Vec<u32> = Vec::with_capacity(total);
    let mut cell_radius: Vec<Distance> = Vec::with_capacity(total);
    let mut cell_furthest_ball: Vec<u32> = Vec::with_capacity(total);
    let mut cell_furthest_pid: Vec<PointId> = Vec::with_capacity(total);
    let mut adj: Vec<Vec<(u32, Distance)>> = Vec::with_capacity(total);
    let mut heap = IndexedCellHeap::with_capacity(total);

    // Seed cell 0 with `t2`'s root and every right subtree along `t1`'s left spine (excluding leaf `p0`).
    let mut head0 = NULL_NODE;
    let mut push_ball_to_0 = |bid: u32, head: &mut u32| {
        let bn = ball_node(bid);
        ball_dist[bid as usize] = oracle.dist(p0, bn.center);
        next_ball[bid as usize] = *head;
        *head = bid;
    };
    push_ball_to_0(offset2, &mut head0);
    let mut spine = 0u32;
    while !t1[spine as usize].is_leaf() {
        let r_child = t1[spine as usize].right;
        push_ball_to_0(r_child, &mut head0);
        spine = t1[spine as usize].left;
    }

    let (r0, fb0, fp0) = scan_ball_cell(head0, &next_ball, &ball_dist, &ball_node);
    cell_center.push(p0);
    cell_head.push(head0);
    cell_radius.push(r0);
    cell_furthest_ball.push(fb0);
    cell_furthest_pid.push(fp0);
    adj.push(Vec::new());
    heap.register_cell();
    heap.update(0, &cell_radius, &cell_furthest_pid);

    let mut seen_stamp: Vec<u32> = Vec::with_capacity(total);
    seen_stamp.push(0);
    let mut stamp: u32 = 0;
    let mut parent_nbrs: Vec<(u32, Distance)> = Vec::with_capacity(64);
    let mut touched_cells: Vec<(u32, Distance)> = Vec::with_capacity(64);
    let mut two_hop: Vec<u32> = Vec::with_capacity(128);
    let mut split_stack: Vec<(u32, Distance, Option<Distance>)> = Vec::with_capacity(64);
    let mut drain_stack: Vec<u32> = Vec::with_capacity(64);
    let mut total_adj_edges: usize = 0;
    let adj_edge_budget = total.max(2048).saturating_mul(48);

    while order.len() < total {
        let Some(parent_cell) = heap.pop_max(&cell_radius, &cell_furthest_pid) else {
            break;
        };
        let top_ball = cell_furthest_ball[parent_cell];
        let top_node = ball_node(top_ball);

        // Lazy tidy: if the ball realizing the cell's upper bound is internal, split it into
        // its two children inside `parent_cell` (monotonically non-increasing out-radius!).
        if !top_node.is_leaf() {
            let p_center = cell_center[parent_cell];
            let d_parent = ball_dist[top_ball as usize];
            let (l_ball, r_ball) = ball_children(top_ball);
            // Unlink `top_ball` from `parent_cell`.
            unlink_ball(&mut cell_head[parent_cell], &mut next_ball, top_ball);
            // Insert left child (reusing `d_parent` with 0 distance calls!) and right child.
            ball_dist[l_ball as usize] = d_parent;
            next_ball[l_ball as usize] = cell_head[parent_cell];
            cell_head[parent_cell] = l_ball;

            let r_node = ball_node(r_ball);
            ball_dist[r_ball as usize] = oracle.dist(p_center, r_node.center);
            next_ball[r_ball as usize] = cell_head[parent_cell];
            cell_head[parent_cell] = r_ball;

            let old_r = cell_radius[parent_cell];
            let (new_r, new_fb, new_fp) =
                scan_ball_cell(cell_head[parent_cell], &next_ball, &ball_dist, &ball_node);
            cell_radius[parent_cell] = new_r;
            cell_furthest_ball[parent_cell] = new_fb;
            cell_furthest_pid[parent_cell] = new_fp;
            if new_r < old_r * 0.85 {
                total_adj_edges = total_adj_edges.saturating_sub(prune_cell_neighbors(
                    parent_cell,
                    &cell_radius,
                    alpha,
                    &mut adj,
                ));
            }
            heap.update(parent_cell, &cell_radius, &cell_furthest_pid);
            continue;
        }

        let ins_rad = cell_radius[parent_cell];
        let pred_pt = cell_center[parent_cell];
        let new_pt = top_node.center;

        // Fast path for zero-radius suffix (all remaining points are exact duplicates).
        if ins_rad == 0.0 {
            unlink_ball(&mut cell_head[parent_cell], &mut next_ball, top_ball);
            order.push(new_pt);
            predecessors.push(pred_pt);
            radii.push(0.0);
            drain_cell_leaves(
                cell_head[parent_cell],
                pred_pt,
                &next_ball,
                &ball_node,
                &ball_children,
                &mut drain_stack,
                &mut order,
                &mut predecessors,
                &mut radii,
            );
            cell_head[parent_cell] = NULL_NODE;
            while let Some(cid) = heap.pop_max(&cell_radius, &cell_furthest_pid) {
                drain_cell_leaves(
                    cell_head[cid],
                    cell_center[cid],
                    &next_ball,
                    &ball_node,
                    &ball_children,
                    &mut drain_stack,
                    &mut order,
                    &mut predecessors,
                    &mut radii,
                );
                cell_head[cid] = NULL_NODE;
            }
            break;
        }

        // Adaptive high-intrinsic-dimension handoff if neighbor graph saturates or exceeds budget.
        let active_cells = cell_center.len();
        let graph_saturated = (adj[parent_cell].len() > 256
            && adj[parent_cell].len() * 8 > active_cells)
            || total_adj_edges > adj_edge_budget;
        if graph_saturated && total - order.len() > 128 {
            drop(adj);
            drop(heap);
            drop(seen_stamp);
            drop(parent_nbrs);
            drop(touched_cells);
            drop(two_hop);
            drop(split_stack);
            drop(cell_radius);
            drop(cell_furthest_ball);
            drop(cell_furthest_pid);

            let use_sq = oracle.is_euclidean();
            let rem_cap = total - order.len();
            let mut rem_pts = Vec::with_capacity(rem_cap);
            let mut rem_dist = Vec::with_capacity(rem_cap);
            let mut rem_pred = Vec::with_capacity(rem_cap);
            for cid in 0..active_cells {
                let c_center = cell_center[cid];
                let mut cur = cell_head[cid];
                while cur != NULL_NODE {
                    let nxt = next_ball[cur as usize];
                    drain_stack.clear();
                    drain_stack.push(cur);
                    while let Some(b) = drain_stack.pop() {
                        let bn = ball_node(b);
                        if bn.is_leaf() {
                            let pid = bn.center;
                            rem_pts.push(pid);
                            let d = if use_sq {
                                oracle.dist_sq_euclid(c_center, pid)
                            } else {
                                oracle.dist(c_center, pid)
                            };
                            rem_dist.push(d);
                            rem_pred.push(c_center);
                        } else {
                            let (lb, rb) = ball_children(b);
                            drain_stack.push(rb);
                            drain_stack.push(lb);
                        }
                    }
                    cur = nxt;
                }
            }
            drop(cell_center);
            drop(cell_head);
            drop(next_ball);
            drop(ball_dist);
            drop(drain_stack);

            gonzalez_continue(
                oracle,
                use_sq,
                total,
                None,
                &mut order,
                &mut predecessors,
                &mut radii,
                &mut rem_pts,
                &mut rem_dist,
                &mut rem_pred,
            );
            return GreedyPermutation {
                order,
                predecessors,
                radii,
            };
        }

        unlink_ball(&mut cell_head[parent_cell], &mut next_ball, top_ball);
        order.push(new_pt);
        predecessors.push(pred_pt);
        radii.push(ins_rad);

        if order.len() >= total {
            break;
        }

        let new_cell = cell_center.len();
        cell_center.push(new_pt);
        cell_head.push(NULL_NODE);
        cell_radius.push(-1.0);
        cell_furthest_ball.push(NULL_NODE);
        cell_furthest_pid.push(u32::MAX);
        adj.push(Vec::new());
        seen_stamp.push(0);
        heap.register_cell();

        let mut new_max_d = -1.0_f64;
        let mut new_fur_ball = NULL_NODE;
        let mut new_fur_pid = u32::MAX;

        // Snapshot 1-hop neighbors of `parent_cell` before pruning.
        parent_nbrs.clear();
        parent_nbrs.extend_from_slice(&adj[parent_cell]);
        touched_cells.clear();
        touched_cells.push((parent_cell as u32, ins_rad));

        // Step 1a: Rebalance `parent_cell` against `new_cell`.
        {
            let (p_r, p_fb, p_fp, _) = rebalance_ball_cell(
                new_cell,
                new_pt,
                parent_cell,
                pred_pt,
                ins_rad,
                alpha,
                skip_denom,
                oracle,
                &mut cell_head,
                &mut next_ball,
                &mut ball_dist,
                &ball_node,
                &ball_children,
                &mut split_stack,
                &mut new_max_d,
                &mut new_fur_ball,
                &mut new_fur_pid,
            );
            cell_radius[parent_cell] = p_r;
            cell_furthest_ball[parent_cell] = p_fb;
            cell_furthest_pid[parent_cell] = p_fp;
        }

        // Step 1b: Rebalance every 1-hop neighbor `b` of `parent_cell`.
        for &(b_u32, d_pb) in &parent_nbrs {
            let b = b_u32 as usize;
            let rb = cell_radius[b];
            if rb < 0.0 {
                continue;
            }
            if (d_pb - ins_rad).abs() > rb * skip_denom {
                continue;
            }
            let b_center = cell_center[b];
            let d_ab = oracle.dist(new_pt, b_center);
            if d_ab > rb * skip_denom {
                continue;
            }
            let (b_r, b_fb, b_fp, changed) = rebalance_ball_cell(
                new_cell,
                new_pt,
                b,
                b_center,
                d_ab,
                alpha,
                skip_denom,
                oracle,
                &mut cell_head,
                &mut next_ball,
                &mut ball_dist,
                &ball_node,
                &ball_children,
                &mut split_stack,
                &mut new_max_d,
                &mut new_fur_ball,
                &mut new_fur_pid,
            );
            if changed {
                cell_radius[b] = b_r;
                cell_furthest_ball[b] = b_fb;
                cell_furthest_pid[b] = b_fp;
                heap.update(b, &cell_radius, &cell_furthest_pid);
                touched_cells.push((b_u32, d_ab));
            }
        }

        cell_radius[new_cell] = new_max_d;
        cell_furthest_ball[new_cell] = new_fur_ball;
        cell_furthest_pid[new_cell] = new_fur_pid;

        // Steps 2–4: Discover neighbors of `new_cell`, prune stale edges, and re-insert into heap.
        discover_and_prune_neighbors(
            new_cell,
            new_pt,
            new_max_d,
            alpha,
            oracle,
            &cell_center,
            &cell_radius,
            &touched_cells,
            &mut seen_stamp,
            &mut stamp,
            &mut two_hop,
            &mut adj,
            &mut total_adj_edges,
        );
        heap.update(parent_cell, &cell_radius, &cell_furthest_pid);
        heap.update(new_cell, &cell_radius, &cell_furthest_pid);
    }

    GreedyPermutation {
        order,
        predecessors,
        radii,
    }
}

/// Rebalances all points in Voronoi cell `b` against newly created cell `a`, moving points
/// satisfying `d(a, x) < alpha * d(b, x)` to `a` and returning `(b_max_d, b_fur_loc, b_fur_pid, moved_any)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn rebalance_point_cell(
    a: usize,
    a_center: PointId,
    b: usize,
    d_ab: Distance,
    alpha: Distance,
    skip_denom: Distance,
    oracle: &MetricEval<'_>,
    pts: &[PointId],
    cell_head: &mut [u32],
    next_pt: &mut [u32],
    pt_dist: &mut [Distance],
    a_max_d: &mut Distance,
    a_fur_loc: &mut u32,
    a_fur_pid: &mut PointId,
) -> (Distance, u32, PointId, bool) {
    let mut prev = NULL_NODE;
    let mut cur = cell_head[b];
    let mut b_max_d = -1.0_f64;
    let mut b_fur_loc = NULL_NODE;
    let mut b_fur_pid = u32::MAX;
    let mut moved_any = false;
    while cur != NULL_NODE {
        let nxt = next_pt[cur as usize];
        let d_xb = pt_dist[cur as usize];
        let pid = pts[cur as usize];
        // Point-level triangle-inequality skip: d(a, x) >= d(a, b) - d(x, b).
        let moved = if d_xb * skip_denom < d_ab {
            false
        } else {
            let d_xa = oracle.dist(a_center, pid);
            if d_xa < alpha * d_xb {
                if prev == NULL_NODE {
                    cell_head[b] = nxt;
                } else {
                    next_pt[prev as usize] = nxt;
                }
                next_pt[cur as usize] = cell_head[a];
                cell_head[a] = cur;
                pt_dist[cur as usize] = d_xa;
                if d_xa > *a_max_d || (d_xa == *a_max_d && pid < *a_fur_pid) {
                    *a_max_d = d_xa;
                    *a_fur_loc = cur;
                    *a_fur_pid = pid;
                }
                moved_any = true;
                true
            } else {
                false
            }
        };
        if !moved {
            if d_xb > b_max_d || (d_xb == b_max_d && pid < b_fur_pid) {
                b_max_d = d_xb;
                b_fur_loc = cur;
                b_fur_pid = pid;
            }
            prev = cur;
        }
        cur = nxt;
    }
    (b_max_d, b_fur_loc, b_fur_pid, moved_any)
}

/// Discovers neighbors of `new_cell` strictly from `adj[v]` for cells `v` in `touched_cells`
/// (filtered by triangle-inequality lower bounds) and prunes stale edges from every touched cell.
#[allow(clippy::too_many_arguments)]
#[inline]
fn discover_and_prune_neighbors(
    new_cell: usize,
    new_pt: PointId,
    new_max_d: Distance,
    alpha: Distance,
    oracle: &MetricEval<'_>,
    cell_center: &[PointId],
    cell_radius: &[Distance],
    touched_cells: &[(u32, Distance)],
    seen_stamp: &mut [u32],
    stamp: &mut u32,
    two_hop: &mut Vec<u32>,
    adj: &mut [Vec<(u32, Distance)>],
    total_adj_edges: &mut usize,
) {
    if new_max_d >= 0.0 {
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            seen_stamp.fill(0);
            *stamp = 1;
        }
        let s = *stamp;
        seen_stamp[new_cell] = s;
        two_hop.clear();
        for &(v, d_av) in touched_cells {
            let vi = v as usize;
            if seen_stamp[vi] != s {
                seen_stamp[vi] = s;
                if is_neighbor_edge(d_av, new_max_d, cell_radius[vi], alpha) {
                    adj[new_cell].push((v, d_av));
                    adj[vi].push((new_cell as u32, d_av));
                    *total_adj_edges += 2;
                }
            }
            for &(w, d_vw) in &adj[vi] {
                let wi = w as usize;
                if seen_stamp[wi] != s {
                    seen_stamp[wi] = s;
                    let rw = cell_radius[wi];
                    if rw >= 0.0 && is_neighbor_edge((d_av - d_vw).abs(), new_max_d, rw, alpha) {
                        two_hop.push(w);
                    }
                }
            }
        }
        for &w in two_hop.iter() {
            let wi = w as usize;
            let rw = cell_radius[wi];
            let d_aw = oracle.dist(new_pt, cell_center[wi]);
            if is_neighbor_edge(d_aw, new_max_d, rw, alpha) {
                adj[new_cell].push((w, d_aw));
                adj[wi].push((new_cell as u32, d_aw));
                *total_adj_edges += 2;
            }
        }
    }
    for &(cid_u32, _) in touched_cells {
        *total_adj_edges = total_adj_edges.saturating_sub(prune_cell_neighbors(
            cid_u32 as usize,
            cell_radius,
            alpha,
            adj,
        ));
    }
}

#[inline]
fn unlink_ball(head: &mut u32, next_ball: &mut [u32], target: u32) {
    let mut prev = NULL_NODE;
    let mut cur = *head;
    while cur != NULL_NODE {
        let nxt = next_ball[cur as usize];
        if cur == target {
            if prev == NULL_NODE {
                *head = nxt;
            } else {
                next_ball[prev as usize] = nxt;
            }
            return;
        }
        prev = cur;
        cur = nxt;
    }
}

#[inline]
fn scan_ball_cell<F>(
    head: u32,
    next_ball: &[u32],
    ball_dist: &[Distance],
    ball_node: &F,
) -> (Distance, u32, PointId)
where
    F: Fn(u32) -> MergeNode,
{
    let mut max_d = -1.0_f64;
    let mut fur_ball = NULL_NODE;
    let mut fur_pid = u32::MAX;
    let mut cur = head;
    while cur != NULL_NODE {
        let bn = ball_node(cur);
        let out_d = ball_dist[cur as usize] + bn.radius;
        if out_d > max_d || (out_d == max_d && bn.center < fur_pid) {
            max_d = out_d;
            fur_ball = cur;
            fur_pid = bn.center;
        }
        cur = next_ball[cur as usize];
    }
    (max_d, fur_ball, fur_pid)
}

#[allow(clippy::too_many_arguments)]
fn drain_cell_leaves<F, G>(
    head: u32,
    pred_pt: PointId,
    next_ball: &[u32],
    ball_node: &F,
    ball_children: &G,
    drain_stack: &mut Vec<u32>,
    order: &mut Vec<PointId>,
    predecessors: &mut Vec<PointId>,
    radii: &mut Vec<Distance>,
) where
    F: Fn(u32) -> MergeNode,
    G: Fn(u32) -> (u32, u32),
{
    let mut cur = head;
    while cur != NULL_NODE {
        let nxt = next_ball[cur as usize];
        drain_stack.clear();
        drain_stack.push(cur);
        while let Some(b) = drain_stack.pop() {
            let bn = ball_node(b);
            if bn.is_leaf() {
                order.push(bn.center);
                predecessors.push(pred_pt);
                radii.push(0.0);
            } else {
                let (lb, rb) = ball_children(b);
                drain_stack.push(rb);
                drain_stack.push(lb);
            }
        }
        cur = nxt;
    }
}

/// Rebalances all subtree balls in cell `b` against newly created cell `a`, moving whole
/// balls strictly closer to `a`, keeping balls satisfying the $\alpha$-Voronoi bound in `b`,
/// and splitting only balls that straddle the bisector strip.
#[allow(clippy::too_many_arguments)]
fn rebalance_ball_cell<F, G>(
    a: usize,
    a_center: PointId,
    b: usize,
    b_center: PointId,
    d_ab: Distance,
    alpha: Distance,
    skip_denom: Distance,
    oracle: &MetricEval<'_>,
    cell_head: &mut [u32],
    next_ball: &mut [u32],
    ball_dist: &mut [Distance],
    ball_node: &F,
    ball_children: &G,
    split_stack: &mut Vec<(u32, Distance, Option<Distance>)>,
    a_max_d: &mut Distance,
    a_fur_ball: &mut u32,
    a_fur_pid: &mut PointId,
) -> (Distance, u32, PointId, bool)
where
    F: Fn(u32) -> MergeNode,
    G: Fn(u32) -> (u32, u32),
{
    let mut cur = cell_head[b];
    let mut kept_head = NULL_NODE;
    let mut b_max_d = -1.0_f64;
    let mut b_fur_ball = NULL_NODE;
    let mut b_fur_pid = u32::MAX;
    let mut changed = false;

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn push_ball(
        bid: u32,
        d_c: Distance,
        out_c: Distance,
        center: PointId,
        head: &mut u32,
        next_ball: &mut [u32],
        ball_dist: &mut [Distance],
        max_d: &mut Distance,
        fur_ball: &mut u32,
        fur_pid: &mut PointId,
    ) {
        ball_dist[bid as usize] = d_c;
        next_ball[bid as usize] = *head;
        *head = bid;
        if out_c > *max_d || (out_c == *max_d && center < *fur_pid) {
            *max_d = out_c;
            *fur_ball = bid;
            *fur_pid = center;
        }
    }

    while cur != NULL_NODE {
        let nxt = next_ball[cur as usize];
        let d_bx_top = ball_dist[cur as usize];
        let bn_top = ball_node(cur);
        // Fast whole-ball keep via triangle inequality: (1 + alpha) * (d(b, x) + r_x) < d(a, b).
        let out_b = d_bx_top + bn_top.radius;
        if out_b * skip_denom < d_ab {
            push_ball(
                cur,
                d_bx_top,
                out_b,
                bn_top.center,
                &mut kept_head,
                next_ball,
                ball_dist,
                &mut b_max_d,
                &mut b_fur_ball,
                &mut b_fur_pid,
            );
            cur = nxt;
            continue;
        }

        split_stack.clear();
        split_stack.push((cur, d_bx_top, None));
        while let Some((bid, d_bx, cached_d_ax)) = split_stack.pop() {
            let bn = ball_node(bid);
            let r_x = bn.radius;
            let out_bx = d_bx + r_x;
            if cached_d_ax.is_none() && out_bx * skip_denom < d_ab {
                push_ball(
                    bid,
                    d_bx,
                    out_bx,
                    bn.center,
                    &mut kept_head,
                    next_ball,
                    ball_dist,
                    &mut b_max_d,
                    &mut b_fur_ball,
                    &mut b_fur_pid,
                );
                continue;
            }

            let d_ax = cached_d_ax.unwrap_or_else(|| oracle.dist(a_center, bn.center));
            if r_x == 0.0 {
                // Leaf or zero-radius duplicate subtree: exact point-level comparison.
                if d_ax < alpha * d_bx {
                    push_ball(
                        bid,
                        d_ax,
                        d_ax,
                        bn.center,
                        &mut cell_head[a],
                        next_ball,
                        ball_dist,
                        a_max_d,
                        a_fur_ball,
                        a_fur_pid,
                    );
                    changed = true;
                } else {
                    push_ball(
                        bid,
                        d_bx,
                        out_bx,
                        bn.center,
                        &mut kept_head,
                        next_ball,
                        ball_dist,
                        &mut b_max_d,
                        &mut b_fur_ball,
                        &mut b_fur_pid,
                    );
                }
                continue;
            }

            // Whole-ball keep: every point p in x has d(a, p) >= alpha * d(b, p).
            if d_ax - r_x >= alpha * out_bx * TRI_TOL {
                push_ball(
                    bid,
                    d_bx,
                    out_bx,
                    bn.center,
                    &mut kept_head,
                    next_ball,
                    ball_dist,
                    &mut b_max_d,
                    &mut b_fur_ball,
                    &mut b_fur_pid,
                );
                continue;
            }

            // Whole-ball move: every point p in x is strictly closer to `a` than to `b`,
            // and `out(a, x) = d(a, x) + r_x < d(b, x) - r_x <= out(b, x)`.
            if d_ax + r_x < (d_bx - r_x) * (1.0 - 1e-12) {
                push_ball(
                    bid,
                    d_ax,
                    d_ax + r_x,
                    bn.center,
                    &mut cell_head[a],
                    next_ball,
                    ball_dist,
                    a_max_d,
                    a_fur_ball,
                    a_fur_pid,
                );
                changed = true;
                continue;
            }

            // Ball straddles the bisector strip: split into `(left, right)`.
            let (lb, rb) = ball_children(bid);
            changed = true;
            // Left child shares `bn.center`, reusing BOTH `d_bx` and `d_ax` with 0 distance calls!
            split_stack.push((lb, d_bx, Some(d_ax)));
            let rn = ball_node(rb);
            let d_br = oracle.dist(b_center, rn.center);
            split_stack.push((rb, d_br, None));
        }

        cur = nxt;
    }

    cell_head[b] = kept_head;
    (b_max_d, b_fur_ball, b_fur_pid, changed)
}

// ---------------------------------------------------------------------------
// O(n) Topology Construction & Pruned Exact Radii Finalizer
// ---------------------------------------------------------------------------

fn build_topology_from_permutation(n: usize, perm: &GreedyPermutation) -> Vec<GreedyNode> {
    if n == 0 {
        return Vec::new();
    }
    let mut nodes = Vec::with_capacity(2 * n - 1);
    let mut leaf_of_point = vec![NULL_NODE; n];
    let p0 = perm.order[0];
    nodes.push(GreedyNode {
        radius: 0.0,
        center: p0,
        left: NULL_NODE,
        right: NULL_NODE,
        parent_dist: 0.0,
    });
    leaf_of_point[p0 as usize] = 0;

    for i in 1..n {
        let new_pt = perm.order[i];
        let pred_pt = perm.predecessors[i];
        let parent_leaf = leaf_of_point[pred_pt as usize];
        let left_id = nodes.len() as NodeId;
        let right_id = left_id + 1;
        nodes[parent_leaf as usize].left = left_id;
        nodes[parent_leaf as usize].right = right_id;
        nodes.push(GreedyNode {
            radius: 0.0,
            center: pred_pt,
            left: NULL_NODE,
            right: NULL_NODE,
            parent_dist: 0.0,
        });
        nodes.push(GreedyNode {
            radius: 0.0,
            center: new_pt,
            left: NULL_NODE,
            right: NULL_NODE,
            parent_dist: encode_parent_dist(perm.radii[i]),
        });
        leaf_of_point[pred_pt as usize] = left_id;
        leaf_of_point[new_pt as usize] = right_id;
    }
    nodes
}

/// Computes exact tight covering radii bottom-up using pruned ball-tree `farthest()` search
/// over `u.right` (cutting finalization from $O(n h)$ to $O(n)$) and returns tree height.
fn finalize_tree_radii(nodes: &mut [GreedyNode], oracle: &MetricEval<'_>) -> u32 {
    if nodes.is_empty() {
        return 0;
    }
    let mut postorder = Vec::with_capacity(nodes.len() / 2);
    let mut max_depth = 0u32;

    let mut stack: Vec<(NodeId, u32, bool)> = Vec::with_capacity(128);
    stack.push((0, 0, false));
    while let Some((nid, depth, expanded)) = stack.pop() {
        let node = nodes[nid as usize];
        if expanded {
            postorder.push(nid);
            continue;
        }
        if depth > max_depth {
            max_depth = depth;
        }
        if node.is_leaf() {
            nodes[nid as usize].radius = 0.0;
            continue;
        }
        stack.push((nid, depth, true));
        stack.push((node.right, depth + 1, false));
        stack.push((node.left, depth + 1, false));
    }

    let mut far_stack: Vec<(NodeId, Distance)> = Vec::with_capacity(64);
    for nid in postorder {
        let left = nodes[nid as usize].left;
        let right = nodes[nid as usize].right;
        let center = nodes[nid as usize].center;

        // Exact tight covering ball radius via pruned ball-tree farthest search on `right`.
        let mut rad = nodes[left as usize].radius;
        let d_rr = oracle.dist(center, nodes[right as usize].center);
        if d_rr + nodes[right as usize].radius > rad {
            far_stack.clear();
            far_stack.push((right, d_rr));
            while let Some((w, dw)) = far_stack.pop() {
                let wn = nodes[w as usize];
                if dw + wn.radius <= rad {
                    continue;
                }
                if wn.is_leaf() {
                    if dw > rad {
                        rad = dw;
                    }
                    continue;
                }
                let lw = wn.left;
                let rw = wn.right;
                // Left child shares `wn.center`, reusing `dw` with 0 distance calls.
                let d_rw = oracle.dist(center, nodes[rw as usize].center);
                let ub_l = dw + nodes[lw as usize].radius;
                let ub_r = d_rw + nodes[rw as usize].radius;
                if ub_l >= ub_r {
                    if ub_r > rad {
                        far_stack.push((rw, d_rw));
                    }
                    if ub_l > rad {
                        far_stack.push((lw, dw));
                    }
                } else {
                    if ub_l > rad {
                        far_stack.push((lw, dw));
                    }
                    if ub_r > rad {
                        far_stack.push((rw, d_rw));
                    }
                }
            }
        }
        nodes[nid as usize].radius = rad;
    }
    max_depth
}

#[cfg(feature = "ndarray")]
fn collect_rows(points: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    Ok(crate::types::borrow_array_view(points)?.into_owned())
}

#[cfg(test)]
mod size_tests {
    use super::GreedyNode;

    #[test]
    fn greedy_node_is_24_bytes() {
        assert_eq!(std::mem::size_of::<GreedyNode>(), 24);
    }
}
