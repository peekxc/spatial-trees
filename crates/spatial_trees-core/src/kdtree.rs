//! Arena-allocated axis-aligned $k$-d tree supporting $L_p$ metrics, sliding-midpoint and median splits.

use std::sync::OnceLock;

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

use crate::bounds::{AabbView, box_root_uncontained, point_interval_max_gap, validate_box};
use crate::inspect::KdTreeStructure;
use crate::knn_sink::{KnnIndexTarget, SMALL_K_MAX, SmallKnnSink, TopKSink};
use crate::metrics::{Euclidean, LpMetric, Metric, euclid_dist_sq_unrolled};
use crate::parallel::{
    build_csr_with_scratch, fill_knn_into_with_scratch, fill_rows_and_scalar_with_scratch,
    map_with_scratch,
};
use crate::tree::{MetricTree, aabb_binary_metric_tree_methods, compute_binary_aabb_aux};
use crate::types::{
    CsrGraph, Distance, FlatMatrix, KnnResult, NULL_NODE, NodeId, PointId, TreeError,
    ensure_all_finite, ensure_eps, ensure_radius, ensure_u32_capacity, flat_rows,
};
use crate::veb::{BinaryArenaNode, TreeLayout, compact_lr_arena};

/// Tiny relative tolerance protecting exact pruning against 1-2 ULP incremental FP rounding.
const EXACT_PRUNE_TOL: f64 = 1.0 + 1e-13;

/// Conservative margin for whole-box acceptance in `count_radius` when shrinking `max_dist`.
const MAX_ACCEPT_TOL: f64 = 1.0 + 1e-12;

/// Hyperplane splitting heuristic used during [`KdTree`] construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SplitRule {
    /// Arya–Mount sliding-midpoint split: bisects the longest cell side (breaking ties
    /// by maximum data spread) and slides the cut to avoid empty children.
    #[default]
    SlidingMidpoint,
    /// Balanced median split along the coordinate axis of maximum data spread.
    Median,
}

impl SplitRule {
    /// Parses a canonical split-rule name (`"sliding_midpoint"` or `"median"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "sliding_midpoint" => Ok(Self::SlidingMidpoint),
            "median" => Ok(Self::Median),
            other => Err(TreeError::InvalidParameter(format!(
                "split_rule must be 'sliding_midpoint' or 'median', got '{other}'"
            ))),
        }
    }

    /// Returns the canonical string identifier of this split rule.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SlidingMidpoint => "sliding_midpoint",
            Self::Median => "median",
        }
    }
}

/// Compactly supported radial kernel on $u = d(q, x) / h \in [0, 1]$ ($K(u) = 0$ for $u > 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompactKernel {
    /// Uniform (boxcar / flat) ball kernel: $K(u) = \mathbf{1}_{u \le 1}$.
    #[default]
    Uniform,
    /// Triangular (Bartlett) kernel: $K(u) = (1 - u)\,\mathbf{1}_{u \le 1}$.
    Triangular,
    /// Epanechnikov kernel: $K(u) = (1 - u^2)\,\mathbf{1}_{u \le 1}$.
    Epanechnikov,
    /// Biweight (quartic) kernel: $K(u) = (1 - u^2)^2\,\mathbf{1}_{u \le 1}$.
    Biweight,
    /// Triweight kernel: $K(u) = (1 - u^2)^3\,\mathbf{1}_{u \le 1}$.
    Triweight,
    /// Tricube (LOESS) kernel: $K(u) = (1 - u^3)^3\,\mathbf{1}_{u \le 1}$.
    Tricube,
    /// Cosine kernel: $K(u) = \cos(\tfrac{\pi}{2} u)\,\mathbf{1}_{u \le 1}$.
    Cosine,
}

impl CompactKernel {
    /// Parses a compact kernel identifier (`"uniform"`, `"boxcar"`, `"flat"`, `"triangular"`,
    /// `"epanechnikov"`, `"biweight"`, `"quartic"`, `"triweight"`, `"tricube"`, or `"cosine"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name.to_ascii_lowercase().as_str() {
            "uniform" | "boxcar" | "flat" => Ok(Self::Uniform),
            "triangular" => Ok(Self::Triangular),
            "epanechnikov" => Ok(Self::Epanechnikov),
            "biweight" | "quartic" => Ok(Self::Biweight),
            "triweight" => Ok(Self::Triweight),
            "tricube" => Ok(Self::Tricube),
            "cosine" => Ok(Self::Cosine),
            other => Err(TreeError::InvalidParameter(format!(
                "unknown compact kernel '{other}'; expected 'uniform', 'boxcar', 'flat', \
                 'triangular', 'epanechnikov', 'biweight', 'quartic', 'triweight', \
                 'tricube', or 'cosine'"
            ))),
        }
    }

    /// Evaluates the unnormalized kernel weight from squared normalized radius $u^2 \in [0, 1]$.
    #[inline]
    #[must_use]
    pub fn eval_u_sq(self, u_sq: f64) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Epanechnikov => (1.0 - u_sq).max(0.0),
            Self::Biweight => {
                let t = (1.0 - u_sq).max(0.0);
                t * t
            }
            Self::Triweight => {
                let t = (1.0 - u_sq).max(0.0);
                t * t * t
            }
            Self::Triangular => (1.0 - u_sq.max(0.0).sqrt()).max(0.0),
            Self::Tricube => {
                let u = u_sq.max(0.0).sqrt();
                let t = (1.0 - u * u * u).max(0.0);
                t * t * t
            }
            Self::Cosine => {
                let u = u_sq.max(0.0).sqrt();
                (std::f64::consts::FRAC_PI_2 * u).cos().max(0.0)
            }
        }
    }

    /// Evaluates the unnormalized kernel weight from normalized radius $u \in [0, 1]$.
    #[inline]
    #[must_use]
    pub fn eval_u(self, u: f64) -> f64 {
        match self {
            Self::Uniform => 1.0,
            Self::Triangular => (1.0 - u).max(0.0),
            Self::Epanechnikov => (1.0 - u * u).max(0.0),
            Self::Biweight => {
                let t = (1.0 - u * u).max(0.0);
                t * t
            }
            Self::Triweight => {
                let t = (1.0 - u * u).max(0.0);
                t * t * t
            }
            Self::Tricube => {
                let t = (1.0 - u * u * u).max(0.0);
                t * t * t
            }
            Self::Cosine => (std::f64::consts::FRAC_PI_2 * u).cos().max(0.0),
        }
    }
}

/// Compact 48-byte hot node stored contiguously inside a [`KdTree`] arena.
///
/// Internal nodes store the tight split-axis child bounds `(left_max, right_min)` alongside
/// the parent cell's exact interval `[cut_lo, cut_hi]` along `split_dim`, enabling $O(1)$
/// Arya–Mount incremental bounding-box updates that tighten across empty inter-cluster gaps
/// without storing per-node $2d$-coordinate AABBs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdNode {
    /// Tight maximum coordinate of the left child along `split_dim` (`NaN` for leaves).
    pub left_max: f64,
    /// Tight minimum coordinate of the right child along `split_dim` (`NaN` for leaves).
    pub right_min: f64,
    /// Cell lower bound along `split_dim` (`NaN` for leaves).
    pub cut_lo: f64,
    /// Cell upper bound along `split_dim` (`NaN` for leaves).
    pub cut_hi: f64,
    /// Internal: left child node ID; Leaf: `points_begin` offset into `order`.
    pub left_or_begin: u32,
    /// Internal: right child node ID; Leaf: `points_end` offset into `order`.
    pub right_or_end: u32,
    /// Coordinate axis used to partition this node (`u32::MAX` for leaves).
    pub split_dim: u32,
    /// Number of points contained in this subtree.
    pub count: u32,
}

impl KdNode {
    const fn leaf(begin: usize, end: usize) -> Self {
        Self {
            left_max: f64::NAN,
            right_min: f64::NAN,
            cut_lo: f64::NAN,
            cut_hi: f64::NAN,
            left_or_begin: begin as u32,
            right_or_end: end as u32,
            split_dim: u32::MAX,
            count: (end - begin) as u32,
        }
    }

    /// Returns `true` when this node is a leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.split_dim == u32::MAX
    }

    /// Returns the separating hyperplane coordinate (`NaN` for leaves).
    #[inline]
    #[must_use]
    pub fn split_val(&self) -> f64 {
        if self.is_leaf() {
            f64::NAN
        } else {
            0.5 * (self.left_max + self.right_min)
        }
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

impl BinaryArenaNode for KdNode {
    #[inline]
    fn is_leaf_node(&self) -> bool {
        self.is_leaf()
    }
    #[inline]
    fn left_child(&self) -> NodeId {
        self.left_or_begin
    }
    #[inline]
    fn right_child(&self) -> NodeId {
        self.right_or_end
    }
    #[inline]
    fn set_children(&mut self, left: NodeId, right: NodeId) {
        self.left_or_begin = left;
        self.right_or_end = right;
    }
}

/// Backing coordinate buffer for [`KdTree`].
#[derive(Debug)]
enum CoordStorage {
    /// Owned coordinates permuted into contiguous tree leaf order (`coords[pos * dim..]`).
    OwnedTreeOrder(Vec<f64>),
    /// Externally owned C-contiguous coordinates in caller order (`base[order[pos] * dim..]`),
    /// guaranteed to remain valid and immutable for the lifetime of this [`KdTree`].
    #[cfg(not(target_arch = "wasm32"))]
    BorrowedCallerOrder { ptr: *const f64, len: usize },
}

// SAFETY: `BorrowedCallerOrder` is only created via `unsafe fn KdTree::build_borrowed`, whose
// contract guarantees the backing read-only `f64` buffer outlives the `KdTree` and is not
// mutated concurrently (e.g., pinned `Py<PyArray2<f64>>` in `spatial_trees-py`).
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Send for CoordStorage {}
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Sync for CoordStorage {}

/// Lazily initialized auxiliary buffers for dual-tree traversals and structural inspection.
///
/// Computed bottom-up in $O(d n)$ time on first call to `MetricTree` bounds, `structure()`,
/// or `point_by_id()` (on owned storage) so single-tree builds and queries pay zero AABB
/// memory or construction overhead.
#[derive(Debug, Clone, Default)]
struct KdDualAux {
    parent: Vec<NodeId>,
    depth: Vec<u32>,
    points_begin: Vec<u32>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
    furthest_descendant_dist: Vec<Distance>,
    inv_order: Vec<PointId>,
}

/// Arena-allocated $k$-d tree for exact spatial indexing in $\mathbb{R}^d$ under $L_p$ metrics.
///
/// Hot 40-byte nodes and tree-ordered (or caller-borrowed) point coordinates live in flat
/// contiguous buffers so single-tree queries use $O(1)$ Arya–Mount incremental bounds without
/// pointer chasing or eager per-node bounding-box arrays. Tight per-node AABBs and dual-tree
/// metadata are computed bottom-up in $O(d n)$ on demand.
#[derive(Debug)]
pub struct KdTree<M: Metric = LpMetric> {
    metric: M,
    split_rule: SplitRule,
    layout: TreeLayout,
    leaf_size: usize,
    n_points: usize,
    dim: usize,
    height: u32,
    nodes: Vec<KdNode>,
    root_min: Vec<f64>,
    root_max: Vec<f64>,
    /// Maps tree position `pos` -> caller point ID.
    order: Vec<PointId>,
    coords: CoordStorage,
    dual_aux: OnceLock<KdDualAux>,
    node_coord_sums: OnceLock<Vec<f64>>,
}

impl<M: Metric> Clone for KdTree<M> {
    fn clone(&self) -> Self {
        let coords = match &self.coords {
            CoordStorage::OwnedTreeOrder(buf) => CoordStorage::OwnedTreeOrder(buf.clone()),
            #[cfg(not(target_arch = "wasm32"))]
            CoordStorage::BorrowedCallerOrder { ptr, len } => {
                // Materialize an owned tree-ordered copy so clones never dangle.
                let raw = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                CoordStorage::OwnedTreeOrder(gather_tree_order_coords(raw, &self.order, self.dim))
            }
        };
        Self {
            metric: self.metric.clone(),
            split_rule: self.split_rule,
            layout: self.layout,
            leaf_size: self.leaf_size,
            n_points: self.n_points,
            dim: self.dim,
            height: self.height,
            nodes: self.nodes.clone(),
            root_min: self.root_min.clone(),
            root_max: self.root_max.clone(),
            order: self.order.clone(),
            coords,
            dual_aux: OnceLock::new(),
            node_coord_sums: OnceLock::new(),
        }
    }
}

impl<M: Metric> KdTree<M> {
    /// Builds a $k$-d tree from a 2D row-major `points` view of shape `(n_points, dim)`,
    /// copying coordinates into contiguous tree leaf order.
    ///
    /// # Errors
    /// Returns [`TreeError`] if `metric` does not support AABB bounds, `dim == 0`,
    /// `leaf_size == 0`, `points` contains non-finite values, or `n_points` exceeds `u32` capacity.
    #[cfg(feature = "ndarray")]
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: M,
        leaf_size: usize,
        split_rule: SplitRule,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        validate_build_params(&metric, (n_points, dim), leaf_size)?;
        let raw_coords = crate::types::borrow_array_view(points)?;
        Self::build_validated(
            &raw_coords,
            n_points,
            dim,
            metric,
            leaf_size,
            split_rule,
            |order| CoordStorage::OwnedTreeOrder(gather_tree_order_coords(&raw_coords, order, dim)),
        )
    }

    /// Builds a $k$-d tree from a flat row-major [`FlatMatrix`] without `ndarray`.
    ///
    /// # Errors
    /// Returns [`TreeError`] if `metric` does not support AABB bounds, `dim == 0`,
    /// `leaf_size == 0`, `points` contains non-finite values, or `n_points` exceeds `u32` capacity.
    pub fn build_flat(
        points: FlatMatrix<'_>,
        metric: M,
        leaf_size: usize,
        split_rule: SplitRule,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        validate_build_params(&metric, (n_points, dim), leaf_size)?;
        ensure_all_finite(points.as_slice(), "points")?;
        Self::build_validated(
            points.as_slice(),
            n_points,
            dim,
            metric,
            leaf_size,
            split_rule,
            |order| {
                CoordStorage::OwnedTreeOrder(gather_tree_order_coords(
                    points.as_slice(),
                    order,
                    dim,
                ))
            },
        )
    }

    fn build_validated(
        raw_coords: &[f64],
        n_points: usize,
        dim: usize,
        metric: M,
        leaf_size: usize,
        split_rule: SplitRule,
        make_storage: impl FnOnce(&[PointId]) -> CoordStorage,
    ) -> Result<Self, TreeError> {
        if n_points == 0 {
            return Ok(Self::empty(metric, split_rule, leaf_size, dim));
        }

        let (root_min, root_max) = compute_root_aabb(raw_coords, n_points, dim);
        let (nodes, order, height) = build_kd_arena(
            raw_coords, n_points, dim, leaf_size, split_rule, &root_min, &root_max,
        );
        let coords = make_storage(&order);
        Ok(KdTree {
            metric,
            split_rule,
            layout: TreeLayout::Dfs,
            leaf_size,
            n_points,
            dim,
            height,
            nodes,
            root_min,
            root_max,
            order,
            coords,
            dual_aux: OnceLock::new(),
            node_coord_sums: OnceLock::new(),
        })
    }

    /// Builds a $k$-d tree borrowing caller-owned C-contiguous `(n_points, dim)` coordinates
    /// without allocating a coordinate copy.
    ///
    /// # Safety
    /// The caller must guarantee that the backing slice at `(ptr, n_points * dim)` remains
    /// valid, readable, and **unmutated** for the entire lifetime of the returned [`KdTree`].
    ///
    /// # Errors
    /// Returns [`TreeError`] if `metric` does not support AABB bounds, `dim == 0`,
    /// `leaf_size == 0`, `points` contains non-finite values, or `n_points` exceeds `u32` capacity.
    #[cfg(not(target_arch = "wasm32"))]
    pub unsafe fn build_borrowed(
        ptr: *const f64,
        n_points: usize,
        dim: usize,
        metric: M,
        leaf_size: usize,
        split_rule: SplitRule,
    ) -> Result<Self, TreeError> {
        validate_build_params(&metric, (n_points, dim), leaf_size)?;
        let len = n_points * dim;
        if n_points == 0 {
            return Ok(Self::empty(metric, split_rule, leaf_size, dim));
        }
        // SAFETY: Caller guarantees `(ptr, len)` is valid for reads for the lifetime of `Self`.
        let raw_coords = unsafe { std::slice::from_raw_parts(ptr, len) };
        ensure_all_finite(raw_coords, "points")?;
        Self::build_validated(
            raw_coords,
            n_points,
            dim,
            metric,
            leaf_size,
            split_rule,
            |_| CoordStorage::BorrowedCallerOrder { ptr, len },
        )
    }

    fn empty(metric: M, split_rule: SplitRule, leaf_size: usize, dim: usize) -> Self {
        Self {
            metric,
            split_rule,
            layout: TreeLayout::Dfs,
            leaf_size,
            n_points: 0,
            dim,
            height: 0,
            nodes: Vec::new(),
            root_min: Vec::new(),
            root_max: Vec::new(),
            order: Vec::new(),
            coords: CoordStorage::OwnedTreeOrder(Vec::new()),
            dual_aux: OnceLock::new(),
            node_coord_sums: OnceLock::new(),
        }
    }

    /// Returns `true` if this tree borrows externally owned coordinates (`copy_data = false`).
    #[inline]
    #[must_use]
    pub fn is_borrowed(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            matches!(self.coords, CoordStorage::BorrowedCallerOrder { .. })
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    /// Returns a reference to the tree's metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> &M {
        &self.metric
    }

    /// Returns the splitting rule used to construct this tree.
    #[inline]
    #[must_use]
    pub fn split_rule(&self) -> SplitRule {
        self.split_rule
    }

    /// Returns the configured maximum leaf bucket size.
    #[inline]
    #[must_use]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Returns the maximum depth of the tree (0 when empty or containing a single root).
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

    /// Materializes indexed coordinates in flat row-major caller order `(n_points, dim)`.
    #[must_use]
    pub fn points_in_caller_order(&self) -> Vec<f64> {
        match &self.coords {
            CoordStorage::OwnedTreeOrder(coords) => {
                let mut points = vec![0.0_f64; self.n_points * self.dim];
                for (pos, &caller_id) in self.order.iter().enumerate() {
                    let dst = caller_id as usize * self.dim;
                    let src = pos * self.dim;
                    points[dst..dst + self.dim].copy_from_slice(&coords[src..src + self.dim]);
                }
                points
            }
            #[cfg(not(target_arch = "wasm32"))]
            CoordStorage::BorrowedCallerOrder { ptr, len } => {
                if *len == 0 {
                    Vec::new()
                } else {
                    // SAFETY: Backing buffer is valid for the lifetime of `self`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }.to_vec()
                }
            }
        }
    }

    /// Returns the lazily computed tight axis-aligned bounding box of `node`.
    #[inline]
    #[must_use]
    pub fn node_aabb(&self, node: NodeId) -> AabbView<'_> {
        let aux = self.dual_aux();
        let start = node as usize * self.dim;
        AabbView::new(
            &aux.aabb_mins[start..start + self.dim],
            &aux.aabb_maxs[start..start + self.dim],
        )
    }

    /// Returns the coordinate slice of the point at tree position `pos`.
    #[inline]
    #[must_use]
    pub fn point_at_pos(&self, pos: usize) -> &[f64] {
        match &self.coords {
            CoordStorage::OwnedTreeOrder(coords) => {
                let start = pos * self.dim;
                &coords[start..start + self.dim]
            }
            #[cfg(not(target_arch = "wasm32"))]
            CoordStorage::BorrowedCallerOrder { ptr, len } => {
                let pid = self.order[pos] as usize;
                let start = pid * self.dim;
                // SAFETY: Backing buffer is valid for the lifetime of `self`.
                let raw = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                &raw[start..start + self.dim]
            }
        }
    }

    /// Returns the coordinate slice for caller point identifier `id`.
    #[inline]
    #[must_use]
    pub fn point_by_id(&self, id: PointId) -> &[f64] {
        match &self.coords {
            CoordStorage::OwnedTreeOrder(coords) => {
                let pos = self.dual_aux().inv_order[id as usize] as usize;
                let start = pos * self.dim;
                &coords[start..start + self.dim]
            }
            #[cfg(not(target_arch = "wasm32"))]
            CoordStorage::BorrowedCallerOrder { ptr, len } => {
                let start = id as usize * self.dim;
                // SAFETY: Backing buffer is valid for the lifetime of `self`.
                let raw = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                &raw[start..start + self.dim]
            }
        }
    }

    #[inline]
    fn dual_aux(&self) -> &KdDualAux {
        self.dual_aux.get_or_init(|| self.build_dual_aux())
    }

    /// Computes parent links, depths, tight AABBs (bottom-up in $O(d n)$), furthest-descendant
    /// bounds, and `inv_order` lazily on first demand.
    fn build_dual_aux(&self) -> KdDualAux {
        let n_nodes = self.nodes.len();
        let d = self.dim;
        if n_nodes == 0 {
            return KdDualAux::default();
        }
        let aux = compute_binary_aabb_aux(
            &self.nodes,
            d,
            &self.order,
            KdNode::is_leaf,
            |n| (n.left_or_begin, n.right_or_end),
            |pos| self.point_at_pos(pos),
        );

        let mut furthest_descendant_dist = vec![0.0_f64; n_nodes];
        let mut center_buf = vec![0.0_f64; d];
        let mut left_center = vec![0.0_f64; d];
        let mut right_center = vec![0.0_f64; d];
        for &nid in &aux.postorder {
            let node = self.nodes[nid as usize];
            let off = nid as usize * d;
            let aabb = AabbView::new(&aux.aabb_mins[off..off + d], &aux.aabb_maxs[off..off + d]);
            aabb.write_center(&mut center_buf);
            if node.is_leaf() {
                let mut max_raw = 0.0_f64;
                for pos in node.left_or_begin as usize..node.right_or_end as usize {
                    max_raw = max_raw.max(
                        self.metric
                            .raw_distance(&center_buf, self.point_at_pos(pos)),
                    );
                }
                furthest_descendant_dist[nid as usize] = self.metric.finalize_distance(max_raw);
            } else {
                let l = node.left_or_begin as usize;
                let r = node.right_or_end as usize;
                let (loff, roff) = (l * d, r * d);
                for j in 0..d {
                    left_center[j] = 0.5 * (aux.aabb_mins[loff + j] + aux.aabb_maxs[loff + j]);
                    right_center[j] = 0.5 * (aux.aabb_mins[roff + j] + aux.aabb_maxs[roff + j]);
                }
                let half_diag = self.metric.max_dist_point_aabb(&center_buf, aabb);
                let via_l =
                    self.metric.distance(&center_buf, &left_center) + furthest_descendant_dist[l];
                let via_r =
                    self.metric.distance(&center_buf, &right_center) + furthest_descendant_dist[r];
                furthest_descendant_dist[nid as usize] = half_diag.min(via_l.max(via_r));
            }
        }

        KdDualAux {
            parent: aux.parent,
            depth: aux.depth,
            points_begin: aux.points_begin,
            aabb_mins: aux.aabb_mins,
            aabb_maxs: aux.aabb_maxs,
            furthest_descendant_dist,
            inv_order: aux.inv_order,
        }
    }

    /// Computes exact $k$ nearest neighbors for every row of `queries`.
    ///
    /// If `k > self.num_points()`, the returned column width is clamped to `self.num_points()`.
    /// Ties at identical distance are broken deterministically by smaller caller [`PointId`].
    #[cfg(feature = "ndarray")]
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        self.query_knn_approx(queries, k, 0.0)
    }

    /// Computes exact (`eps = 0.0`) or $(1 + \varepsilon)$-approximate $k$ nearest neighbors
    /// for every row of `queries`.
    #[cfg(feature = "ndarray")]
    pub fn query_knn_approx(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        let k_eff = k.min(self.n_points);
        let num_queries = queries.nrows();
        let mut indices = vec![0u32; num_queries * k_eff];
        let mut distances = vec![0.0_f64; num_queries * k_eff];
        self.query_knn_approx_into(queries, k, eps, &mut indices, &mut distances)?;
        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Computes exact (`eps = 0.0`) or $(1 + \varepsilon)$-approximate $k$-NN over a [`FlatMatrix`].
    pub fn query_knn_approx_flat(
        &self,
        queries: FlatMatrix<'_>,
        k: usize,
        eps: Distance,
    ) -> Result<KnnResult, TreeError> {
        let (q_coords, num_queries) = flat_rows(queries, self.dim)?;
        let k_eff = k.min(self.n_points);
        let mut indices = vec![0u32; num_queries * k_eff];
        let mut distances = vec![0.0_f64; num_queries * k_eff];
        self.query_knn_approx_slice_into(
            q_coords,
            num_queries,
            k,
            eps,
            &mut indices,
            &mut distances,
        )?;
        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Computes exact or $(1 + \varepsilon)$-approximate $k$-NN directly into caller-allocated
    /// flat `(num_queries, k_eff)` `i64` index and `f64` distance slices (zero extra copies).
    #[cfg(feature = "ndarray")]
    pub fn query_knn_approx_into_i64(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: Distance,
        out_indices: &mut [i64],
        out_distances: &mut [Distance],
    ) -> Result<(), TreeError> {
        self.query_knn_approx_into(queries, k, eps, out_indices, out_distances)
    }

    #[cfg(feature = "ndarray")]
    fn query_knn_approx_into<I: KnnIndexTarget>(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        eps: Distance,
        out_indices: &mut [I],
        out_distances: &mut [Distance],
    ) -> Result<(), TreeError> {
        let (q_coords, num_queries) = crate::types::query_rows(queries, self.dim)?;
        self.query_knn_approx_slice_into(&q_coords, num_queries, k, eps, out_indices, out_distances)
    }

    fn query_knn_approx_slice_into<I: KnnIndexTarget>(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        k: usize,
        eps: Distance,
        out_indices: &mut [I],
        out_distances: &mut [Distance],
    ) -> Result<(), TreeError> {
        ensure_eps!(eps);
        let k_eff = k.min(self.n_points);
        let expected = num_queries * k_eff;
        if out_indices.len() != expected || out_distances.len() != expected {
            return Err(TreeError::InvalidParameter(format!(
                "output buffers must have length {expected}, got ({}, {})",
                out_indices.len(),
                out_distances.len()
            )));
        }
        if num_queries == 0 || k_eff == 0 {
            return Ok(());
        }

        let is_euc = matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean));
        let raw_prune_scale = if eps == 0.0 {
            EXACT_PRUNE_TOL
        } else {
            self.metric.raw_from_distance(1.0 / (1.0 + eps)) * EXACT_PRUNE_TOL
        };

        // Monomorphize only the hot Euclidean small-k path; route large-k and non-Euclidean
        // metrics through one shared generic kernel to keep binary and WASM size minimal.
        if is_euc && k_eff <= SMALL_K_MAX {
            match &self.coords {
                CoordStorage::OwnedTreeOrder(buf) => self.run_knn_batch_euc_small(
                    TreeOrderCoords {
                        coords: buf,
                        dim: self.dim,
                    },
                    q_coords,
                    num_queries,
                    k_eff,
                    raw_prune_scale,
                    out_indices,
                    out_distances,
                ),
                #[cfg(not(target_arch = "wasm32"))]
                CoordStorage::BorrowedCallerOrder { ptr, len } => {
                    // SAFETY: Backing buffer is valid for the lifetime of `self`.
                    let raw = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                    self.run_knn_batch_euc_small(
                        CallerOrderCoords {
                            coords: raw,
                            order: &self.order,
                            dim: self.dim,
                        },
                        q_coords,
                        num_queries,
                        k_eff,
                        raw_prune_scale,
                        out_indices,
                        out_distances,
                    )
                }
            }
        } else {
            self.run_knn_batch_generic(
                q_coords,
                num_queries,
                k_eff,
                raw_prune_scale,
                is_euc,
                out_indices,
                out_distances,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_knn_batch_euc_small<C: CoordAccess, I: KnnIndexTarget>(
        &self,
        coords: C,
        q_coords: &[f64],
        num_queries: usize,
        k_eff: usize,
        raw_prune_scale: f64,
        out_indices: &mut [I],
        out_distances: &mut [Distance],
    ) {
        let dim = self.dim;
        let nodes = &self.nodes;
        let order = &self.order;
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);

        fill_knn_into_with_scratch(
            out_indices,
            out_distances,
            num_queries,
            k_eff,
            || {
                (
                    SmallKnnSink::new(k_eff),
                    Vec::<(NodeId, Distance)>::with_capacity(64),
                )
            },
            |(sink, stack), qi, idx_row, dist_row| {
                let q = &q_coords[qi * dim..(qi + 1) * dim];
                sink.reset(k_eff);
                stack.clear();
                let root_lb = Euclidean.min_raw_point_aabb(q, root_aabb);
                macro_rules! run_dim {
                    ($d:literal) => {
                        knn_search_euc_small::<$d, _>(
                            nodes,
                            order,
                            coords,
                            q,
                            dim,
                            root_lb,
                            raw_prune_scale,
                            sink,
                            stack,
                        )
                    };
                }
                #[cfg(not(target_arch = "wasm32"))]
                match dim {
                    2 => run_dim!(2),
                    3 => run_dim!(3),
                    4 => run_dim!(4),
                    _ => run_dim!(0),
                }
                #[cfg(target_arch = "wasm32")]
                run_dim!(0);
                sink.write_sorted_with(|d| Euclidean.finalize_distance(d), idx_row, dist_row);
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_knn_batch_generic<I: KnnIndexTarget>(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        k_eff: usize,
        raw_prune_scale: f64,
        is_euc: bool,
        out_indices: &mut [I],
        out_distances: &mut [Distance],
    ) {
        let dim = self.dim;
        let nodes = &self.nodes;
        let order = &self.order;
        let metric = &self.metric;
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);

        fill_knn_into_with_scratch(
            out_indices,
            out_distances,
            num_queries,
            k_eff,
            || {
                (
                    TopKSink::new(k_eff),
                    Vec::<(NodeId, Distance)>::with_capacity(64),
                )
            },
            |(sink, stack), qi, idx_row, dist_row| {
                let q = &q_coords[qi * dim..(qi + 1) * dim];
                sink.reset_with_k(k_eff);
                stack.clear();

                let root_lb = metric.min_raw_point_aabb(q, root_aabb);
                knn_search_generic_incremental(
                    nodes,
                    order,
                    self,
                    metric,
                    q,
                    dim,
                    root_lb,
                    raw_prune_scale,
                    is_euc,
                    sink,
                    stack,
                );
                sink.write_sorted_with(|d| metric.finalize_distance(d), idx_row, dist_row);
            },
        );
    }

    /// Counts reference points within closed radius `radius` ($d(q, x) \le r$) for every query row
    /// using whole-box acceptance without materializing CSR neighbor arrays.
    #[cfg(feature = "ndarray")]
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (q_coords, num_queries) = crate::types::query_rows(queries, self.dim)?;
        self.count_radius_slice(&q_coords, num_queries, radius)
    }

    /// Counts reference points within closed radius `radius` over a [`FlatMatrix`].
    pub fn count_radius_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (q_coords, num_queries) = flat_rows(queries, self.dim)?;
        self.count_radius_slice(q_coords, num_queries, radius)
    }

    fn count_radius_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        ensure_radius!(radius);
        if num_queries == 0 || self.n_points == 0 {
            return Ok(vec![0; num_queries]);
        }

        let dim = self.dim;
        let nodes = &self.nodes;
        let metric = &self.metric;
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let raw_r = metric.raw_from_distance(radius);
        let raw_r_tol = if raw_r.is_infinite() {
            f64::INFINITY
        } else {
            raw_r * EXACT_PRUNE_TOL
        };
        let is_euc = matches!(metric.lp_kind(), Some(LpMetric::Euclidean));

        let counts = map_with_scratch(
            num_queries,
            || Vec::<(NodeId, Distance, Distance)>::with_capacity(64),
            |stack, qi| {
                let q = &q_coords[qi * dim..(qi + 1) * dim];
                let root_min_d = metric.min_raw_point_aabb(q, root_aabb);
                if root_min_d > raw_r_tol {
                    return 0;
                }
                let root_max_d = metric.max_raw_point_aabb(q, root_aabb);
                if root_max_d * MAX_ACCEPT_TOL < raw_r {
                    return self.n_points;
                }
                stack.clear();
                stack.push((0, root_min_d, root_max_d));
                let mut count = 0usize;

                while let Some((nid, min_d, max_d)) = stack.pop() {
                    if min_d > raw_r_tol {
                        continue;
                    }
                    let node = nodes[nid as usize];
                    if max_d * MAX_ACCEPT_TOL < raw_r {
                        count += node.count as usize;
                        continue;
                    }
                    if node.is_leaf() {
                        count += self.count_leaf_radius(
                            q,
                            node.left_or_begin as usize,
                            node.right_or_end as usize,
                            raw_r,
                            is_euc,
                        );
                        continue;
                    }
                    let axis = node.split_dim as usize;
                    let qv = q[axis];
                    let old_max = point_interval_max_gap(qv, node.cut_lo, node.cut_hi);
                    let left_max_g = point_interval_max_gap(qv, node.cut_lo, node.left_max);
                    let right_max_g = point_interval_max_gap(qv, node.right_min, node.cut_hi);
                    let left_max_d = metric.shrink_aabb_max_raw(max_d, left_max_g, old_max);
                    let right_max_d = metric.shrink_aabb_max_raw(max_d, right_max_g, old_max);

                    let (near, dist_near, far, dist_far) =
                        step_incremental_bounds(metric, &node, qv, min_d);
                    let (near_max_d, far_max_d) = if near == node.left_or_begin {
                        (left_max_d, right_max_d)
                    } else {
                        (right_max_d, left_max_d)
                    };
                    if dist_far <= raw_r_tol {
                        stack.push((far, dist_far, far_max_d));
                    }
                    if dist_near <= raw_r_tol {
                        stack.push((near, dist_near, near_max_d));
                    }
                }
                count
            },
        );
        Ok(counts)
    }

    fn count_leaf_radius(
        &self,
        query: &[f64],
        begin: usize,
        end: usize,
        raw_r: Distance,
        is_euc: bool,
    ) -> usize {
        let mut count = 0usize;
        if is_euc {
            for pos in begin..end {
                if sq_dist_for_dim(query, self.point_at_pos(pos), raw_r) <= raw_r {
                    count += 1;
                }
            }
        } else {
            for pos in begin..end {
                if self.metric.raw_distance(query, self.point_at_pos(pos)) <= raw_r {
                    count += 1;
                }
            }
        }
        count
    }

    #[inline]
    fn node_coord_sums(&self) -> &[f64] {
        self.node_coord_sums
            .get_or_init(|| self.build_node_coord_sums())
    }

    fn build_node_coord_sums(&self) -> Vec<f64> {
        let n_nodes = self.nodes.len();
        let d = self.dim;
        if n_nodes == 0 {
            return Vec::new();
        }
        let mut postorder = Vec::with_capacity(n_nodes);
        let mut stack = Vec::with_capacity(64);
        stack.push((0u32, false));
        while let Some((nid, expanded)) = stack.pop() {
            let node = self.nodes[nid as usize];
            if expanded || node.is_leaf() {
                postorder.push(nid);
            } else {
                stack.push((nid, true));
                stack.push((node.right_or_end, false));
                stack.push((node.left_or_begin, false));
            }
        }
        let mut sums = vec![0.0_f64; n_nodes * d];
        for &nid in &postorder {
            let node = self.nodes[nid as usize];
            let off = nid as usize * d;
            if node.is_leaf() {
                for pos in node.left_or_begin as usize..node.right_or_end as usize {
                    let pt = self.point_at_pos(pos);
                    for j in 0..d {
                        sums[off + j] += pt[j];
                    }
                }
            } else {
                let loff = node.left_or_begin as usize * d;
                let roff = node.right_or_end as usize * d;
                for j in 0..d {
                    sums[off + j] = sums[loff + j] + sums[roff + j];
                }
            }
        }
        sums
    }

    /// Computes kernel-weighted ball centroids and weight sums within closed radius `radius`
    /// ($d(q, x) \le r$) for every query row without materializing CSR neighbor arrays.
    ///
    /// For [`CompactKernel::Uniform`], fully enclosed subtrees are accepted in $O(1)$ using
    /// lazy per-node coordinate sums. Queries whose closed ball has zero total weight return
    /// their own query coordinates alongside a `0.0` weight sum.
    #[cfg(feature = "ndarray")]
    pub fn radius_means(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
        kernel: CompactKernel,
    ) -> Result<(Vec<f64>, Vec<f64>), TreeError> {
        let (q_coords, num_queries) = crate::types::query_rows(queries, self.dim)?;
        self.radius_means_slice(&q_coords, num_queries, radius, kernel)
    }

    /// Computes kernel-weighted ball centroids and weight sums over a [`FlatMatrix`].
    pub fn radius_means_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
        kernel: CompactKernel,
    ) -> Result<(Vec<f64>, Vec<f64>), TreeError> {
        let (q_coords, num_queries) = flat_rows(queries, self.dim)?;
        self.radius_means_slice(q_coords, num_queries, radius, kernel)
    }

    fn radius_means_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        radius: Distance,
        kernel: CompactKernel,
    ) -> Result<(Vec<f64>, Vec<f64>), TreeError> {
        ensure_radius!(radius);
        let dim = self.dim;
        if num_queries == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.n_points == 0 {
            return Ok((q_coords.to_vec(), vec![0.0; num_queries]));
        }

        let nodes = &self.nodes;
        let metric = &self.metric;
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let raw_r = metric.raw_from_distance(radius);
        let raw_r_tol = if raw_r.is_infinite() {
            f64::INFINITY
        } else {
            raw_r * EXACT_PRUNE_TOL
        };
        let is_euc = matches!(metric.lp_kind(), Some(LpMetric::Euclidean));
        let inv_r = if radius > 0.0 && radius.is_finite() {
            1.0 / radius
        } else {
            0.0
        };
        let inv_r_sq = inv_r * inv_r;
        let uniform = kernel == CompactKernel::Uniform;
        let node_sums = if uniform { self.node_coord_sums() } else { &[] };

        let mut means_out = vec![0.0_f64; num_queries * dim];
        let mut weights_out = vec![0.0_f64; num_queries];

        if uniform {
            fill_rows_and_scalar_with_scratch(
                &mut means_out,
                &mut weights_out,
                num_queries,
                dim,
                || Vec::<(NodeId, Distance, Distance)>::with_capacity(64),
                |stack, qi, mean_row| {
                    let q = &q_coords[qi * dim..(qi + 1) * dim];
                    let root_min_d = metric.min_raw_point_aabb(q, root_aabb);
                    if root_min_d > raw_r_tol {
                        mean_row.copy_from_slice(q);
                        return 0.0;
                    }
                    let root_max_d = metric.max_raw_point_aabb(q, root_aabb);
                    if root_max_d * MAX_ACCEPT_TOL < raw_r {
                        let w = self.n_points as f64;
                        let inv_w = 1.0 / w;
                        for j in 0..dim {
                            mean_row[j] = node_sums[j] * inv_w;
                        }
                        return w;
                    }
                    mean_row.fill(0.0);
                    let mut w_sum = 0.0_f64;
                    stack.clear();
                    stack.push((0, root_min_d, root_max_d));
                    while let Some((nid, min_d, max_d)) = stack.pop() {
                        if min_d > raw_r_tol {
                            continue;
                        }
                        let node = nodes[nid as usize];
                        if max_d * MAX_ACCEPT_TOL < raw_r {
                            let off = nid as usize * dim;
                            for j in 0..dim {
                                mean_row[j] += node_sums[off + j];
                            }
                            w_sum += node.count as f64;
                            continue;
                        }
                        if node.is_leaf() {
                            w_sum += self.accum_leaf_means_uniform(
                                q,
                                node.left_or_begin as usize,
                                node.right_or_end as usize,
                                raw_r,
                                is_euc,
                                mean_row,
                            );
                            continue;
                        }
                        let axis = node.split_dim as usize;
                        let qv = q[axis];
                        let old_max = point_interval_max_gap(qv, node.cut_lo, node.cut_hi);
                        let left_max_g = point_interval_max_gap(qv, node.cut_lo, node.left_max);
                        let right_max_g = point_interval_max_gap(qv, node.right_min, node.cut_hi);
                        let left_max_d = metric.shrink_aabb_max_raw(max_d, left_max_g, old_max);
                        let right_max_d = metric.shrink_aabb_max_raw(max_d, right_max_g, old_max);
                        let (near, dist_near, far, dist_far) =
                            step_incremental_bounds(metric, &node, qv, min_d);
                        let (near_max_d, far_max_d) = if near == node.left_or_begin {
                            (left_max_d, right_max_d)
                        } else {
                            (right_max_d, left_max_d)
                        };
                        if dist_far <= raw_r_tol {
                            stack.push((far, dist_far, far_max_d));
                        }
                        if dist_near <= raw_r_tol {
                            stack.push((near, dist_near, near_max_d));
                        }
                    }
                    if w_sum > 0.0 {
                        let inv_w = 1.0 / w_sum;
                        for val in mean_row.iter_mut() {
                            *val *= inv_w;
                        }
                    } else {
                        mean_row.copy_from_slice(q);
                    }
                    w_sum
                },
            );
        } else {
            fill_rows_and_scalar_with_scratch(
                &mut means_out,
                &mut weights_out,
                num_queries,
                dim,
                || Vec::<(NodeId, Distance)>::with_capacity(64),
                |stack, qi, mean_row| {
                    let q = &q_coords[qi * dim..(qi + 1) * dim];
                    let root_min_d = metric.min_raw_point_aabb(q, root_aabb);
                    if root_min_d > raw_r_tol {
                        mean_row.copy_from_slice(q);
                        return 0.0;
                    }
                    mean_row.fill(0.0);
                    let mut w_sum = 0.0_f64;
                    stack.clear();
                    let mut node_id = 0u32;
                    let mut min_dist = root_min_d;
                    loop {
                        let node = nodes[node_id as usize];
                        if node.is_leaf() {
                            w_sum += self.accum_leaf_means_kernel(
                                q,
                                node.left_or_begin as usize,
                                node.right_or_end as usize,
                                raw_r,
                                inv_r,
                                inv_r_sq,
                                is_euc,
                                kernel,
                                mean_row,
                            );
                            match stack.pop() {
                                Some((nid, lb)) => {
                                    node_id = nid;
                                    min_dist = lb;
                                }
                                None => break,
                            }
                        } else {
                            let axis = node.split_dim as usize;
                            let (near, dist_near, far, dist_far) =
                                step_incremental_bounds(metric, &node, q[axis], min_dist);
                            if dist_far <= raw_r_tol {
                                stack.push((far, dist_far));
                            }
                            if dist_near <= raw_r_tol {
                                node_id = near;
                                min_dist = dist_near;
                            } else {
                                match stack.pop() {
                                    Some((nid, lb)) => {
                                        node_id = nid;
                                        min_dist = lb;
                                    }
                                    None => break,
                                }
                            }
                        }
                    }
                    if w_sum > 0.0 {
                        let inv_w = 1.0 / w_sum;
                        for val in mean_row.iter_mut() {
                            *val *= inv_w;
                        }
                    } else {
                        mean_row.copy_from_slice(q);
                    }
                    w_sum
                },
            );
        }

        Ok((means_out, weights_out))
    }

    fn accum_leaf_means_uniform(
        &self,
        query: &[f64],
        begin: usize,
        end: usize,
        raw_r: Distance,
        is_euc: bool,
        acc: &mut [f64],
    ) -> f64 {
        let dim = self.dim;
        let mut count = 0.0_f64;
        if is_euc {
            for pos in begin..end {
                let pt = self.point_at_pos(pos);
                if sq_dist_for_dim(query, pt, raw_r) <= raw_r {
                    for j in 0..dim {
                        acc[j] += pt[j];
                    }
                    count += 1.0;
                }
            }
        } else {
            for pos in begin..end {
                let pt = self.point_at_pos(pos);
                if self.metric.raw_distance(query, pt) <= raw_r {
                    for j in 0..dim {
                        acc[j] += pt[j];
                    }
                    count += 1.0;
                }
            }
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    fn accum_leaf_means_kernel(
        &self,
        query: &[f64],
        begin: usize,
        end: usize,
        raw_r: Distance,
        inv_r: f64,
        inv_r_sq: f64,
        is_euc: bool,
        kernel: CompactKernel,
        acc: &mut [f64],
    ) -> f64 {
        let dim = self.dim;
        let mut w_sum = 0.0_f64;
        if is_euc {
            for pos in begin..end {
                let pt = self.point_at_pos(pos);
                let d_sq = sq_dist_for_dim(query, pt, raw_r);
                if d_sq <= raw_r {
                    let w = kernel.eval_u_sq(d_sq * inv_r_sq);
                    if w > 0.0 {
                        for j in 0..dim {
                            acc[j] += w * pt[j];
                        }
                        w_sum += w;
                    }
                }
            }
        } else {
            for pos in begin..end {
                let pt = self.point_at_pos(pos);
                let raw_d = self.metric.raw_distance(query, pt);
                if raw_d <= raw_r {
                    let u = self.metric.finalize_distance(raw_d) * inv_r;
                    let w = kernel.eval_u(u);
                    if w > 0.0 {
                        for j in 0..dim {
                            acc[j] += w * pt[j];
                        }
                        w_sum += w;
                    }
                }
            }
        }
        w_sum
    }

    /// Evaluates exact compactly supported radial kernel sums
    /// $\sum_{d(q, x_j) \le r} w_j\, K(d(q, x_j) / r)$ for every query row in any dimension.
    #[cfg(feature = "ndarray")]
    pub fn radius_kernel_sum(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
        kernel: CompactKernel,
        weights: Option<&[f64]>,
    ) -> Result<Vec<f64>, TreeError> {
        let (q_coords, num_queries) = crate::types::query_rows(queries, self.dim)?;
        self.radius_kernel_sum_slice(&q_coords, num_queries, radius, kernel, weights)
    }

    /// Evaluates exact compactly supported radial kernel sums over a [`FlatMatrix`].
    pub fn radius_kernel_sum_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
        kernel: CompactKernel,
        weights: Option<&[f64]>,
    ) -> Result<Vec<f64>, TreeError> {
        let (q_coords, num_queries) = flat_rows(queries, self.dim)?;
        self.radius_kernel_sum_slice(q_coords, num_queries, radius, kernel, weights)
    }

    fn radius_kernel_sum_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        radius: Distance,
        kernel: CompactKernel,
        weights: Option<&[f64]>,
    ) -> Result<Vec<f64>, TreeError> {
        ensure_radius!(radius);
        if let Some(w) = weights {
            if w.len() != self.n_points {
                return Err(TreeError::InvalidParameter(format!(
                    "weights length {} does not match n_points {}",
                    w.len(),
                    self.n_points
                )));
            }
            ensure_all_finite(w, "weights")?;
        }
        if num_queries == 0 || self.n_points == 0 {
            return Ok(vec![0.0; num_queries]);
        }
        if kernel == CompactKernel::Uniform && weights.is_none() {
            let counts = self.count_radius_slice(q_coords, num_queries, radius)?;
            return Ok(counts.into_iter().map(|c| c as f64).collect());
        }

        let dim = self.dim;
        let nodes = &self.nodes;
        let metric = &self.metric;
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let raw_r = metric.raw_from_distance(radius);
        let raw_r_tol = if raw_r.is_infinite() {
            f64::INFINITY
        } else {
            raw_r * EXACT_PRUNE_TOL
        };
        let is_euc = matches!(metric.lp_kind(), Some(LpMetric::Euclidean));
        let inv_r = if radius > 0.0 && radius.is_finite() {
            1.0 / radius
        } else {
            0.0
        };
        let inv_r_sq = inv_r * inv_r;
        // Reorder optional caller weights into tree leaf order once for sequential access.
        let tree_weights: Option<Vec<f64>> =
            weights.map(|w| self.order.iter().map(|&pid| w[pid as usize]).collect());
        let tw_slice = tree_weights.as_deref();

        let sums = map_with_scratch(
            num_queries,
            || Vec::<(NodeId, Distance)>::with_capacity(64),
            |stack, qi| {
                let q = &q_coords[qi * dim..(qi + 1) * dim];
                let root_min_d = metric.min_raw_point_aabb(q, root_aabb);
                if root_min_d > raw_r_tol {
                    return 0.0;
                }
                let mut total = 0.0_f64;
                stack.clear();
                let mut node_id = 0u32;
                let mut min_dist = root_min_d;
                loop {
                    let node = nodes[node_id as usize];
                    if node.is_leaf() {
                        total += self.sum_leaf_kernel(
                            q,
                            node.left_or_begin as usize,
                            node.right_or_end as usize,
                            raw_r,
                            inv_r,
                            inv_r_sq,
                            is_euc,
                            kernel,
                            tw_slice,
                        );
                        match stack.pop() {
                            Some((nid, lb)) => {
                                node_id = nid;
                                min_dist = lb;
                            }
                            None => return total,
                        }
                    } else {
                        let axis = node.split_dim as usize;
                        let (near, dist_near, far, dist_far) =
                            step_incremental_bounds(metric, &node, q[axis], min_dist);
                        if dist_far <= raw_r_tol {
                            stack.push((far, dist_far));
                        }
                        if dist_near <= raw_r_tol {
                            node_id = near;
                            min_dist = dist_near;
                        } else {
                            match stack.pop() {
                                Some((nid, lb)) => {
                                    node_id = nid;
                                    min_dist = lb;
                                }
                                None => return total,
                            }
                        }
                    }
                }
            },
        );
        Ok(sums)
    }

    #[allow(clippy::too_many_arguments)]
    fn sum_leaf_kernel(
        &self,
        query: &[f64],
        begin: usize,
        end: usize,
        raw_r: Distance,
        inv_r: f64,
        inv_r_sq: f64,
        is_euc: bool,
        kernel: CompactKernel,
        tree_weights: Option<&[f64]>,
    ) -> f64 {
        let mut total = 0.0_f64;
        if is_euc {
            for pos in begin..end {
                let d_sq = sq_dist_for_dim(query, self.point_at_pos(pos), raw_r);
                if d_sq <= raw_r {
                    let k_val = kernel.eval_u_sq(d_sq * inv_r_sq);
                    let w = tree_weights.map_or(1.0, |tw| tw[pos]);
                    total += w * k_val;
                }
            }
        } else {
            for pos in begin..end {
                let raw_d = self.metric.raw_distance(query, self.point_at_pos(pos));
                if raw_d <= raw_r {
                    let u = self.metric.finalize_distance(raw_d) * inv_r;
                    let k_val = kernel.eval_u(u);
                    let w = tree_weights.map_or(1.0, |tw| tw[pos]);
                    total += w * k_val;
                }
            }
        }
        total
    }

    /// Returns sorted caller point IDs inside the closed $d$-dimensional box `[low, high]`.
    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<PointId>, TreeError> {
        validate_box(low, high, self.dim)?;
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }

        // Check root intersection and count axes where the root box is not yet contained.
        let Some(root_unc) = box_root_uncontained(&self.root_min, &self.root_max, low, high) else {
            return Ok(Vec::new());
        };

        let mut hits = Vec::new();
        let mut stack = vec![(0u32, root_unc)];
        let mut collect_stack = Vec::<NodeId>::new();
        while let Some((node_id, unc)) = stack.pop() {
            let node = self.nodes[node_id as usize];
            if unc == 0 {
                // Entire cell is enclosed in `[low, high]`; gather all leaf point IDs.
                collect_stack.clear();
                collect_stack.push(node_id);
                while let Some(cid) = collect_stack.pop() {
                    let cn = self.nodes[cid as usize];
                    if cn.is_leaf() {
                        hits.extend_from_slice(
                            &self.order[cn.left_or_begin as usize..cn.right_or_end as usize],
                        );
                    } else {
                        collect_stack.push(cn.right_or_end);
                        collect_stack.push(cn.left_or_begin);
                    }
                }
                continue;
            }
            if node.is_leaf() {
                for pos in node.left_or_begin as usize..node.right_or_end as usize {
                    let pt = self.point_at_pos(pos);
                    if (0..self.dim).all(|j| pt[j] >= low[j] && pt[j] <= high[j]) {
                        hits.push(self.order[pos]);
                    }
                }
                continue;
            }
            let axis = node.split_dim as usize;
            let lo = low[axis];
            let hi = high[axis];
            let was_unc = usize::from(node.cut_lo < lo || node.cut_hi > hi);
            if node.right_min <= hi {
                let right_unc =
                    unc - was_unc + usize::from(node.right_min < lo || node.cut_hi > hi);
                stack.push((node.right_or_end, right_unc));
            }
            if node.left_max >= lo {
                let left_unc = unc - was_unc + usize::from(node.cut_lo < lo || node.left_max > hi);
                stack.push((node.left_or_begin, left_unc));
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }

    /// Computes all neighbors within closed radius `radius` ($d(q, x) \le r$) for every query row.
    ///
    /// Returns a canonical CSR graph whose rows are sorted by ascending `(distance, point_id)`.
    #[cfg(feature = "ndarray")]
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (q_coords, num_queries) = crate::types::query_rows(queries, self.dim)?;
        self.query_radius_slice(&q_coords, num_queries, radius)
    }

    /// Computes all neighbors within closed radius `radius` over a [`FlatMatrix`].
    pub fn query_radius_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (q_coords, num_queries) = flat_rows(queries, self.dim)?;
        self.query_radius_slice(q_coords, num_queries, radius)
    }

    fn query_radius_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        ensure_radius!(radius);
        if num_queries == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(num_queries));
        }

        let dim = self.dim;
        let nodes = &self.nodes;
        let metric = &self.metric;
        let root_aabb = AabbView::new(&self.root_min, &self.root_max);
        let raw_r = metric.raw_from_distance(radius);
        let raw_r_tol = if raw_r.is_infinite() {
            f64::INFINITY
        } else {
            raw_r * EXACT_PRUNE_TOL
        };
        let is_euc = matches!(metric.lp_kind(), Some(LpMetric::Euclidean));

        Ok(build_csr_with_scratch(
            num_queries,
            || Vec::<(NodeId, Distance)>::with_capacity(64),
            |stack, qi, row_hits| {
                let q = &q_coords[qi * dim..(qi + 1) * dim];
                let root_lb = metric.min_raw_point_aabb(q, root_aabb);
                if root_lb > raw_r_tol {
                    return;
                }
                stack.clear();
                let mut node_id = 0u32;
                let mut min_dist = root_lb;
                loop {
                    let node = nodes[node_id as usize];
                    if node.is_leaf() {
                        self.collect_leaf_radius(
                            q,
                            node.left_or_begin as usize,
                            node.right_or_end as usize,
                            raw_r,
                            is_euc,
                            row_hits,
                        );
                        match stack.pop() {
                            Some((nid, lb)) => {
                                node_id = nid;
                                min_dist = lb;
                            }
                            None => return,
                        }
                    } else {
                        let axis = node.split_dim as usize;
                        let qv = q[axis];
                        let (near, dist_near, far, dist_far) =
                            step_incremental_bounds(metric, &node, qv, min_dist);
                        if dist_far <= raw_r_tol {
                            stack.push((far, dist_far));
                        }
                        if dist_near <= raw_r_tol {
                            node_id = near;
                            min_dist = dist_near;
                        } else {
                            match stack.pop() {
                                Some((nid, lb)) => {
                                    node_id = nid;
                                    min_dist = lb;
                                }
                                None => return,
                            }
                        }
                    }
                }
            },
        ))
    }

    fn collect_leaf_radius(
        &self,
        query: &[f64],
        begin: usize,
        end: usize,
        raw_r: Distance,
        is_euc: bool,
        hits: &mut Vec<(Distance, PointId)>,
    ) {
        if is_euc {
            for (offset, &pid) in self.order[begin..end].iter().enumerate() {
                let d = sq_dist_for_dim(query, self.point_at_pos(begin + offset), raw_r);
                if d <= raw_r {
                    hits.push((d.max(0.0).sqrt(), pid));
                }
            }
        } else {
            for (offset, &pid) in self.order[begin..end].iter().enumerate() {
                let raw_d = self
                    .metric
                    .raw_distance(query, self.point_at_pos(begin + offset));
                if raw_d <= raw_r {
                    hits.push((self.metric.finalize_distance(raw_d), pid));
                }
            }
        }
    }

    /// Reorders the node arena in $O(n)$ time into the specified memory layout (`Dfs`, `Bfs`,
    /// or cache-oblivious `Veb`) without altering query results.
    pub fn compact(&mut self, layout: TreeLayout) {
        self.layout = layout;
        compact_lr_arena(&mut self.nodes, layout);
        // Invalidate cached auxiliary arrays so they are rebuilt in the new node order.
        self.dual_aux = OnceLock::new();
        self.node_coord_sums = OnceLock::new();
    }

    /// Exports a read-only structural snapshot for SVG/notebook visualization and WASM rendering.
    #[must_use]
    pub fn structure(&self) -> KdTreeStructure {
        let aux = self.dual_aux();
        let n_nodes = self.nodes.len();
        let mut left = Vec::with_capacity(n_nodes);
        let mut right = Vec::with_capacity(n_nodes);
        let mut counts = Vec::with_capacity(n_nodes);
        let mut split_dim = Vec::with_capacity(n_nodes);
        let mut split_val = Vec::with_capacity(n_nodes);

        for node in &self.nodes {
            left.push(node.left());
            right.push(node.right());
            counts.push(node.count);
            split_dim.push(node.split_dim);
            split_val.push(node.split_val());
        }

        KdTreeStructure {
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
            aabb_mins: aux.aabb_mins.clone(),
            aabb_maxs: aux.aabb_maxs.clone(),
            points: self.points_in_caller_order(),
        }
    }
}

impl<M: Metric> MetricTree for KdTree<M> {
    aabb_binary_metric_tree_methods!(dual_aux, furthest_descendant_dist, point_by_id);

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
        let q_pos = self.nodes[self_node as usize].left_or_begin as usize + self_offset;
        let r_pos = other.nodes[other_node as usize].left_or_begin as usize + other_offset;
        let a = self.point_at_pos(q_pos);
        let b = other.point_at_pos(r_pos);
        if matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean)) {
            euclid_dist_sq_unrolled(a, b)
        } else {
            self.metric.raw_distance(a, b)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    fn boruvka_eval_leaf_pair(
        &self,
        q_node: NodeId,
        r_node: NodeId,
        dsu: &crate::dsu::DisjointSet,
        node_comp: &[u32],
        comp_best_dist: &mut [Distance],
        comp_best_edge: &mut [[PointId; 2]],
        core_raw: Option<&[Distance]>,
    ) -> Option<u64> {
        if !matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean)) {
            return None;
        }
        let CoordStorage::OwnedTreeOrder(coords) = &self.coords else {
            return None;
        };
        let qn = self.nodes[q_node as usize];
        let rn = self.nodes[r_node as usize];
        let q_begin = qn.left_or_begin as usize;
        let q_end = qn.right_or_end as usize;
        let r_begin = rn.left_or_begin as usize;
        let r_end = rn.right_or_end as usize;
        let qc_node = node_comp[q_node as usize];
        let rc_node = node_comp[r_node as usize];
        let same_leaf = q_node == r_node;
        let dim = self.dim;
        let order = &self.order;
        let mut count = 0u64;

        #[inline(always)]
        fn update_comp(
            cp: usize,
            u: PointId,
            v: PointId,
            dist: Distance,
            comp_best_dist: &mut [Distance],
            comp_best_edge: &mut [[PointId; 2]],
        ) {
            let cur_d = comp_best_dist[cp];
            if dist > cur_d {
                return;
            }
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            let better = dist < cur_d || {
                let [bu, bv] = comp_best_edge[cp];
                (lo, hi) < (bu, bv)
            };
            if better {
                comp_best_dist[cp] = dist;
                comp_best_edge[cp] = [lo, hi];
            }
        }

        // Cache r-leaf component IDs and optional core distances on the stack (<= 64 points typical).
        let r_len = r_end - r_begin;
        let mut r_comps_stack = [0u32; 64];
        let mut r_comps_heap = Vec::new();
        let r_comps: &mut [u32] = if r_len <= 64 {
            &mut r_comps_stack[..r_len]
        } else {
            r_comps_heap.resize(r_len, 0);
            &mut r_comps_heap
        };
        if rc_node != u32::MAX {
            r_comps.fill(rc_node);
        } else {
            for ri in 0..r_len {
                r_comps[ri] = dsu.parent_of(order[r_begin + ri]);
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn boruvka_leaf_kernel<const DIM: usize>(
            coords: &[f64],
            order: &[PointId],
            dim: usize,
            q_begin: usize,
            q_end: usize,
            r_begin: usize,
            same_leaf: bool,
            qc_node: u32,
            r_comps: &[u32],
            dsu: &crate::dsu::DisjointSet,
            core_raw: Option<&[Distance]>,
            comp_best_dist: &mut [Distance],
            comp_best_edge: &mut [[PointId; 2]],
        ) -> u64 {
            let mut count = 0u64;
            for q_pos in q_begin..q_end {
                let qp = order[q_pos];
                let cp = if qc_node != u32::MAX {
                    qc_node
                } else {
                    dsu.parent_of(qp)
                };
                let cp_u = cp as usize;
                let mut cp_best = comp_best_dist[cp_u];
                let q_core = core_raw.map_or(0.0, |c| c[qp as usize]);
                let q_slice = if DIM == 0 {
                    &coords[q_pos * dim..(q_pos + 1) * dim]
                } else {
                    &coords[q_pos * DIM..(q_pos + 1) * DIM]
                };
                let ri_start = if same_leaf { q_pos - q_begin + 1 } else { 0 };
                for (ri, &cr) in r_comps.iter().enumerate().skip(ri_start) {
                    if cp == cr {
                        continue;
                    }
                    let r_pos = r_begin + ri;
                    let rp = order[r_pos];
                    let mut d = match DIM {
                        2 => {
                            let dx = q_slice[0] - unsafe { *coords.get_unchecked(r_pos * 2) };
                            let dy = q_slice[1] - unsafe { *coords.get_unchecked(r_pos * 2 + 1) };
                            dx * dx + dy * dy
                        }
                        3 => {
                            let d0 = q_slice[0] - unsafe { *coords.get_unchecked(r_pos * 3) };
                            let d1 = q_slice[1] - unsafe { *coords.get_unchecked(r_pos * 3 + 1) };
                            let d2 = q_slice[2] - unsafe { *coords.get_unchecked(r_pos * 3 + 2) };
                            d0 * d0 + d1 * d1 + d2 * d2
                        }
                        _ => euclid_dist_sq_unrolled(
                            q_slice,
                            &coords[r_pos * dim..(r_pos + 1) * dim],
                        ),
                    };
                    if let Some(cores) = core_raw {
                        d = d.max(q_core).max(cores[rp as usize]);
                    }
                    if d <= cp_best {
                        update_comp(cp_u, qp, rp, d, comp_best_dist, comp_best_edge);
                        cp_best = comp_best_dist[cp_u];
                    }
                    let cr_u = cr as usize;
                    if d <= comp_best_dist[cr_u] {
                        update_comp(cr_u, qp, rp, d, comp_best_dist, comp_best_edge);
                    }
                    count += 1;
                }
            }
            count
        }

        macro_rules! run_boruvka {
            ($d:literal) => {
                boruvka_leaf_kernel::<$d>(
                    coords,
                    order,
                    dim,
                    q_begin,
                    q_end,
                    r_begin,
                    same_leaf,
                    qc_node,
                    r_comps,
                    dsu,
                    core_raw,
                    comp_best_dist,
                    comp_best_edge,
                )
            };
        }
        count += match dim {
            2 => run_boruvka!(2),
            3 => run_boruvka!(3),
            _ => run_boruvka!(0),
        };
        Some(count)
    }
}

#[cfg(test)]
mod size_tests {
    use super::KdNode;

    #[test]
    fn kd_node_is_48_bytes() {
        assert_eq!(std::mem::size_of::<KdNode>(), 48);
    }
}

// ---------------------------------------------------------------------------
// Zero-overhead coordinate accessors & k-NN candidate sinks
// ---------------------------------------------------------------------------

trait CoordAccess: Copy + Sync {
    fn row(&self, pos: usize) -> &[f64];
}

#[derive(Clone, Copy)]
struct TreeOrderCoords<'a> {
    coords: &'a [f64],
    dim: usize,
}

impl CoordAccess for TreeOrderCoords<'_> {
    #[inline(always)]
    fn row(&self, pos: usize) -> &[f64] {
        let start = pos * self.dim;
        // SAFETY: `pos < n_points` and `coords.len() == n_points * dim`.
        unsafe { self.coords.get_unchecked(start..start + self.dim) }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct CallerOrderCoords<'a> {
    coords: &'a [f64],
    order: &'a [PointId],
    dim: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl CoordAccess for CallerOrderCoords<'_> {
    #[inline(always)]
    fn row(&self, pos: usize) -> &[f64] {
        // SAFETY: `pos < order.len()` and `order[pos] < n_points`.
        let pid = unsafe { *self.order.get_unchecked(pos) } as usize;
        let start = pid * self.dim;
        unsafe { self.coords.get_unchecked(start..start + self.dim) }
    }
}

// ---------------------------------------------------------------------------
// Arya–Mount O(1) incremental k-NN & specialized Euclidean leaf kernels
// ---------------------------------------------------------------------------

#[inline(always)]
fn prune_limit_from_worst(worst_raw: f64, raw_prune_scale: f64) -> f64 {
    if worst_raw.is_infinite() {
        f64::INFINITY
    } else {
        worst_raw * raw_prune_scale
    }
}

#[inline(always)]
fn step_incremental_bounds<DM: Metric>(
    metric: &DM,
    node: &KdNode,
    qv: f64,
    min_dist: Distance,
) -> (NodeId, Distance, NodeId, Distance) {
    if qv <= node.left_max {
        let old_gap = (node.cut_lo - qv).max(0.0);
        let dist_far = metric
            .advance_aabb_raw(min_dist, node.right_min - qv, old_gap)
            .unwrap_or(min_dist);
        (node.left_or_begin, min_dist, node.right_or_end, dist_far)
    } else if qv >= node.right_min {
        let old_gap = (qv - node.cut_hi).max(0.0);
        let dist_far = metric
            .advance_aabb_raw(min_dist, qv - node.left_max, old_gap)
            .unwrap_or(min_dist);
        (node.right_or_end, min_dist, node.left_or_begin, dist_far)
    } else {
        // Query lies inside the empty gap `(left_max, right_min)` between children (`old_gap == 0`).
        let gap_l = qv - node.left_max;
        let gap_r = node.right_min - qv;
        let dist_l = metric
            .advance_aabb_raw(min_dist, gap_l, 0.0)
            .unwrap_or(min_dist);
        let dist_r = metric
            .advance_aabb_raw(min_dist, gap_r, 0.0)
            .unwrap_or(min_dist);
        if gap_l <= gap_r {
            (node.left_or_begin, dist_l, node.right_or_end, dist_r)
        } else {
            (node.right_or_end, dist_r, node.left_or_begin, dist_l)
        }
    }
}

/// Hot monomorphized Euclidean small-$k$ incremental $k$-NN traversal with compile-time
/// dimension register hoisting (`DIM = 2, 3, 4`; `DIM = 0` for dynamic `dim`).
#[allow(clippy::too_many_arguments)]
fn knn_search_euc_small<const DIM: usize, C: CoordAccess>(
    nodes: &[KdNode],
    order: &[PointId],
    coords: C,
    query: &[f64],
    dim: usize,
    root_lb: Distance,
    raw_prune_scale: f64,
    sink: &mut SmallKnnSink,
    stack: &mut Vec<(NodeId, Distance)>,
) {
    let q0 = if DIM >= 2 {
        unsafe { *query.get_unchecked(0) }
    } else {
        0.0
    };
    let q1 = if DIM >= 2 {
        unsafe { *query.get_unchecked(1) }
    } else {
        0.0
    };
    let q2 = if DIM >= 3 {
        unsafe { *query.get_unchecked(2) }
    } else {
        0.0
    };
    let q3 = if DIM >= 4 {
        unsafe { *query.get_unchecked(3) }
    } else {
        0.0
    };

    let mut node_id = 0u32;
    let mut min_dist = root_lb;
    let mut prune_limit = f64::INFINITY;

    loop {
        // SAFETY: Node IDs produced by `KdBuilder` are strictly in `0..nodes.len()`.
        let node = unsafe { *nodes.get_unchecked(node_id as usize) };
        if node.is_leaf() {
            let begin = node.left_or_begin as usize;
            let end = node.right_or_end as usize;
            let mut worst = sink.worst_raw();
            if DIM == 2 {
                for pos in begin..end {
                    let p = coords.row(pos);
                    let d0 = q0 - unsafe { *p.get_unchecked(0) };
                    let d1 = q1 - unsafe { *p.get_unchecked(1) };
                    let d = d0 * d0 + d1 * d1;
                    if d <= worst {
                        sink.try_insert(d, unsafe { *order.get_unchecked(pos) });
                        worst = sink.worst_raw();
                    }
                }
            } else if DIM == 3 {
                for pos in begin..end {
                    let p = coords.row(pos);
                    let d0 = q0 - unsafe { *p.get_unchecked(0) };
                    let d1 = q1 - unsafe { *p.get_unchecked(1) };
                    let d2 = q2 - unsafe { *p.get_unchecked(2) };
                    let d = d0 * d0 + d1 * d1 + d2 * d2;
                    if d <= worst {
                        sink.try_insert(d, unsafe { *order.get_unchecked(pos) });
                        worst = sink.worst_raw();
                    }
                }
            } else if DIM == 4 {
                for pos in begin..end {
                    let p = coords.row(pos);
                    let d0 = q0 - unsafe { *p.get_unchecked(0) };
                    let d1 = q1 - unsafe { *p.get_unchecked(1) };
                    let d2 = q2 - unsafe { *p.get_unchecked(2) };
                    let d3 = q3 - unsafe { *p.get_unchecked(3) };
                    let d = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
                    if d <= worst {
                        sink.try_insert(d, unsafe { *order.get_unchecked(pos) });
                        worst = sink.worst_raw();
                    }
                }
            } else {
                scan_leaf_euclidean(coords, order, query, dim, begin, end, sink);
                worst = sink.worst_raw();
            }
            prune_limit = prune_limit_from_worst(worst, raw_prune_scale);
            if !pop_next_within_bound(stack, prune_limit, &mut node_id, &mut min_dist) {
                return;
            }
        } else {
            let axis = node.split_dim as usize;
            let qv = unsafe { *query.get_unchecked(axis) };
            let (near, dist_near, far, dist_far) =
                step_incremental_bounds(&Euclidean, &node, qv, min_dist);
            if dist_far <= prune_limit {
                stack.push((far, dist_far));
            }
            if dist_near <= prune_limit {
                node_id = near;
                min_dist = dist_near;
            } else if !pop_next_within_bound(stack, prune_limit, &mut node_id, &mut min_dist) {
                return;
            }
        }
    }
}

/// Shared incremental $k$-NN traversal for non-Euclidean metrics and large $k > 32$.
#[allow(clippy::too_many_arguments)]
fn knn_search_generic_incremental<M: Metric>(
    nodes: &[KdNode],
    order: &[PointId],
    tree: &KdTree<M>,
    metric: &M,
    query: &[f64],
    dim: usize,
    root_lb: Distance,
    raw_prune_scale: f64,
    is_euc: bool,
    sink: &mut TopKSink,
    stack: &mut Vec<(NodeId, Distance)>,
) {
    let _ = dim;
    let mut node_id = 0u32;
    let mut min_dist = root_lb;
    let mut prune_limit = f64::INFINITY;

    loop {
        let node = nodes[node_id as usize];
        if node.is_leaf() {
            let begin = node.left_or_begin as usize;
            let end = node.right_or_end as usize;
            let mut worst = sink.bound();
            if is_euc {
                for (offset, &pid) in order[begin..end].iter().enumerate() {
                    let d = sq_dist_for_dim(query, tree.point_at_pos(begin + offset), worst);
                    if d <= worst {
                        sink.push(d, pid);
                        worst = sink.bound();
                    }
                }
            } else {
                for (offset, &pid) in order[begin..end].iter().enumerate() {
                    let raw_dist = metric.raw_distance(query, tree.point_at_pos(begin + offset));
                    if raw_dist <= worst {
                        sink.push(raw_dist, pid);
                        worst = sink.bound();
                    }
                }
            }
            prune_limit = prune_limit_from_worst(worst, raw_prune_scale);
            if !pop_next_within_bound(stack, prune_limit, &mut node_id, &mut min_dist) {
                return;
            }
        } else {
            let axis = node.split_dim as usize;
            let qv = query[axis];
            let (near, dist_near, far, dist_far) =
                step_incremental_bounds(metric, &node, qv, min_dist);
            if dist_far <= prune_limit {
                stack.push((far, dist_far));
            }
            if dist_near <= prune_limit {
                node_id = near;
                min_dist = dist_near;
            } else if !pop_next_within_bound(stack, prune_limit, &mut node_id, &mut min_dist) {
                return;
            }
        }
    }
}

#[inline(always)]
fn pop_next_within_bound(
    stack: &mut Vec<(NodeId, Distance)>,
    prune_limit: f64,
    node_id: &mut NodeId,
    min_dist: &mut Distance,
) -> bool {
    while let Some((next_id, next_lb)) = stack.pop() {
        if next_lb <= prune_limit {
            *node_id = next_id;
            *min_dist = next_lb;
            return true;
        }
    }
    false
}

#[inline(always)]
fn scan_leaf_euclidean<C: CoordAccess>(
    coords: C,
    order: &[PointId],
    query: &[f64],
    _dim: usize,
    begin: usize,
    end: usize,
    sink: &mut SmallKnnSink,
) {
    let mut worst = sink.worst_raw();
    for pos in begin..end {
        let d = sq_dist_for_dim(query, coords.row(pos), worst);
        if d <= worst {
            sink.try_insert(d, unsafe { *order.get_unchecked(pos) });
            worst = sink.worst_raw();
        }
    }
}

#[inline(always)]
fn sq_dist_for_dim(q: &[f64], p: &[f64], bound: f64) -> f64 {
    if q.len() <= 32 {
        euclid_dist_sq_unrolled(q, p)
    } else {
        sq_dist_early_abort(q, p, bound)
    }
}

#[inline(always)]
fn sq_dist_early_abort(q: &[f64], p: &[f64], bound: f64) -> f64 {
    let dim = q.len();
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;
    let mut j = 0usize;
    while j + 16 <= dim {
        for off in (0..16).step_by(4) {
            let k = j + off;
            let d0 = unsafe { *q.get_unchecked(k) - *p.get_unchecked(k) };
            let d1 = unsafe { *q.get_unchecked(k + 1) - *p.get_unchecked(k + 1) };
            let d2 = unsafe { *q.get_unchecked(k + 2) - *p.get_unchecked(k + 2) };
            let d3 = unsafe { *q.get_unchecked(k + 3) - *p.get_unchecked(k + 3) };
            a0 += d0 * d0;
            a1 += d1 * d1;
            a2 += d2 * d2;
            a3 += d3 * d3;
        }
        if (a0 + a1) + (a2 + a3) > bound {
            return f64::INFINITY;
        }
        j += 16;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while j < dim {
        let dj = unsafe { *q.get_unchecked(j) - *p.get_unchecked(j) };
        acc += dj * dj;
        j += 1;
    }
    acc
}

// ---------------------------------------------------------------------------
// Input validation, zero-copy borrowing, and O(n log n) builder
// ---------------------------------------------------------------------------

fn validate_build_params<M: Metric>(
    metric: &M,
    shape: (usize, usize),
    leaf_size: usize,
) -> Result<(), TreeError> {
    if !metric.supports_aabb() {
        return Err(TreeError::UnsupportedMetric(format!(
            "KdTree requires an AABB-compatible Lp metric, got '{}'",
            metric.name()
        )));
    }
    let (n_points, dim) = shape;
    if dim == 0 {
        return Err(TreeError::InvalidParameter(
            "points must have at least 1 dimension".to_string(),
        ));
    }
    if leaf_size == 0 {
        return Err(TreeError::InvalidParameter(
            "leaf_size must be at least 1".to_string(),
        ));
    }
    ensure_u32_capacity(n_points)
}

fn gather_tree_order_coords(raw_coords: &[f64], order: &[PointId], dim: usize) -> Vec<f64> {
    let mut coords = vec![0.0_f64; order.len() * dim];
    #[cfg(feature = "parallel")]
    if order.len() >= 8192 {
        use rayon::prelude::*;
        const CHUNK_ROWS: usize = 64;
        coords
            .par_chunks_mut(CHUNK_ROWS * dim)
            .zip(order.par_chunks(CHUNK_ROWS))
            .for_each(|(dst_chunk, pid_chunk)| {
                for (slot, &pid) in pid_chunk.iter().enumerate() {
                    let src = pid as usize * dim;
                    let dst = slot * dim;
                    dst_chunk[dst..dst + dim].copy_from_slice(&raw_coords[src..src + dim]);
                }
            });
        return coords;
    }
    #[inline(always)]
    fn gather_fixed<const D: usize>(coords: &mut [f64], raw_coords: &[f64], order: &[PointId]) {
        for (pos, &pid) in order.iter().enumerate() {
            let src = pid as usize * D;
            let dst = pos * D;
            coords[dst..dst + D].copy_from_slice(&raw_coords[src..src + D]);
        }
    }
    match dim {
        2 => gather_fixed::<2>(&mut coords, raw_coords, order),
        3 => gather_fixed::<3>(&mut coords, raw_coords, order),
        4 => gather_fixed::<4>(&mut coords, raw_coords, order),
        _ => {
            for (pos, &pid) in order.iter().enumerate() {
                let src = pid as usize * dim;
                let dst = pos * dim;
                coords[dst..dst + dim].copy_from_slice(&raw_coords[src..src + dim]);
            }
        }
    }
    coords
}

fn compute_root_aabb(raw_coords: &[f64], n_points: usize, dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mins = vec![f64::INFINITY; dim];
    let mut maxs = vec![f64::NEG_INFINITY; dim];
    for i in 0..n_points {
        let row = &raw_coords[i * dim..(i + 1) * dim];
        for d in 0..dim {
            mins[d] = mins[d].min(row[d]);
            maxs[d] = maxs[d].max(row[d]);
        }
    }
    (mins, maxs)
}

fn build_kd_arena(
    raw_coords: &[f64],
    n_points: usize,
    dim: usize,
    leaf_size: usize,
    split_rule: SplitRule,
    root_min: &[f64],
    root_max: &[f64],
) -> (Vec<KdNode>, Vec<PointId>, u32) {
    let mut order: Vec<PointId> = (0..n_points as PointId).collect();
    let mut cell_min = root_min.to_vec();
    let mut cell_max = root_max.to_vec();

    #[cfg(feature = "parallel")]
    if n_points >= 4096 {
        let (mut nodes, height) = build_kd_parallel(
            raw_coords,
            &mut order,
            0,
            0,
            dim,
            leaf_size,
            split_rule,
            &mut cell_min,
            &mut cell_max,
        );
        nodes.shrink_to_fit();
        return (nodes, order, height);
    }

    let mut builder = KdBuilder::new(raw_coords, &mut order, 0, dim, leaf_size, split_rule);
    let _root = builder.build_node(0, n_points, 0, &mut cell_min, &mut cell_max);
    let mut nodes = builder.nodes;
    let height = builder.height;
    nodes.shrink_to_fit();
    (nodes, order, height)
}

#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn build_kd_parallel(
    raw_coords: &[f64],
    order: &mut [PointId],
    global_begin: usize,
    depth: u32,
    dim: usize,
    leaf_size: usize,
    split_rule: SplitRule,
    cell_min: &mut [f64],
    cell_max: &mut [f64],
) -> (Vec<KdNode>, u32) {
    const PAR_BUILD_MIN_POINTS: usize = 4096;
    const PAR_BUILD_MAX_DEPTH: u32 = 6;
    let count = order.len();
    if count < PAR_BUILD_MIN_POINTS || depth >= PAR_BUILD_MAX_DEPTH || count <= leaf_size {
        let mut builder =
            KdBuilder::new(raw_coords, order, global_begin, dim, leaf_size, split_rule);
        builder.build_node(0, count, depth, cell_min, cell_max);
        return (builder.nodes, builder.height);
    }

    let split = {
        let mut splitter =
            KdBuilder::new(raw_coords, order, global_begin, dim, leaf_size, split_rule);
        splitter.choose_split(0, count, cell_min, cell_max)
    };
    let Some((split_dim, left_max, right_min, mid)) = split else {
        return (
            vec![KdNode::leaf(global_begin, global_begin + count)],
            depth,
        );
    };

    let cut_lo = cell_min[split_dim];
    let cut_hi = cell_max[split_dim];
    let (left_order, right_order) = order.split_at_mut(mid);
    let mut l_min = cell_min.to_vec();
    let mut l_max = cell_max.to_vec();
    l_max[split_dim] = left_max;
    let mut r_min = cell_min.to_vec();
    let mut r_max = cell_max.to_vec();
    r_min[split_dim] = right_min;

    let ((mut l_nodes, l_h), (mut r_nodes, r_h)) = rayon::join(
        || {
            build_kd_parallel(
                raw_coords,
                left_order,
                global_begin,
                depth + 1,
                dim,
                leaf_size,
                split_rule,
                &mut l_min,
                &mut l_max,
            )
        },
        || {
            build_kd_parallel(
                raw_coords,
                right_order,
                global_begin + mid,
                depth + 1,
                dim,
                leaf_size,
                split_rule,
                &mut r_min,
                &mut r_max,
            )
        },
    );

    // Stitch subtrees in exact DFS preorder, producing a layout bit-for-bit identical to sequential build.
    let left_off = 1u32;
    let right_off = 1u32 + l_nodes.len() as u32;
    for node in &mut l_nodes {
        if !node.is_leaf() {
            node.left_or_begin += left_off;
            node.right_or_end += left_off;
        }
    }
    for node in &mut r_nodes {
        if !node.is_leaf() {
            node.left_or_begin += right_off;
            node.right_or_end += right_off;
        }
    }
    let mut merged = Vec::with_capacity(1 + l_nodes.len() + r_nodes.len());
    merged.push(KdNode {
        left_max,
        right_min,
        cut_lo,
        cut_hi,
        left_or_begin: left_off,
        right_or_end: right_off,
        split_dim: split_dim as u32,
        count: count as u32,
    });
    merged.extend(l_nodes);
    merged.extend(r_nodes);
    (merged, l_h.max(r_h))
}

/// Internal arena builder that partitions point indices in place in $O(n \log n)$ time
/// without storing eager per-node $2d$-coordinate AABBs.
struct KdBuilder<'a> {
    raw_coords: &'a [f64],
    order: &'a mut [PointId],
    global_begin: usize,
    dim: usize,
    leaf_size: usize,
    split_rule: SplitRule,
    height: u32,
    nodes: Vec<KdNode>,
    /// Reusable scratch buffers for `SplitRule::Median` tight-spread scans.
    scratch_min: Vec<f64>,
    scratch_max: Vec<f64>,
    /// Reusable per-axis skip flags for degenerate zero-spread axes in `SlidingMidpoint`.
    flat_axes: Vec<bool>,
}

impl<'a> KdBuilder<'a> {
    fn new(
        raw_coords: &'a [f64],
        order: &'a mut [PointId],
        global_begin: usize,
        dim: usize,
        leaf_size: usize,
        split_rule: SplitRule,
    ) -> Self {
        let n_points = order.len();
        let est_nodes = (2 * (n_points / leaf_size.max(1)) + 4).max(1);
        Self {
            raw_coords,
            order,
            global_begin,
            dim,
            leaf_size,
            split_rule,
            height: 0,
            nodes: Vec::with_capacity(est_nodes),
            scratch_min: if split_rule == SplitRule::Median {
                vec![0.0_f64; dim]
            } else {
                Vec::new()
            },
            scratch_max: if split_rule == SplitRule::Median {
                vec![0.0_f64; dim]
            } else {
                Vec::new()
            },
            flat_axes: vec![false; dim],
        }
    }

    #[inline]
    fn coord(&self, point_id: PointId, axis: usize) -> f64 {
        self.raw_coords[point_id as usize * self.dim + axis]
    }

    fn build_node(
        &mut self,
        begin: usize,
        end: usize,
        depth: u32,
        cell_min: &mut [f64],
        cell_max: &mut [f64],
    ) -> NodeId {
        let node_id = self.nodes.len() as NodeId;
        self.height = self.height.max(depth);
        let count = end - begin;
        self.nodes.push(KdNode::leaf(
            self.global_begin + begin,
            self.global_begin + end,
        ));

        if count <= self.leaf_size {
            return node_id;
        }

        let Some((split_dim, left_max, right_min, mid)) =
            self.choose_split(begin, end, cell_min, cell_max)
        else {
            return node_id;
        };

        // Golden invariant: record the exact `[cell_min[a], cell_max[a]]` active at this node
        // and tighten each child's split-axis boundary to `(left_max, right_min)` so empty
        // inter-cluster gaps shrink immediately and incremental bounds stay exact.
        let cut_lo = cell_min[split_dim];
        let cut_hi = cell_max[split_dim];

        let saved_max = cell_max[split_dim];
        cell_max[split_dim] = left_max;
        let left_id = self.build_node(begin, mid, depth + 1, cell_min, cell_max);
        cell_max[split_dim] = saved_max;

        let saved_min = cell_min[split_dim];
        cell_min[split_dim] = right_min;
        let right_id = self.build_node(mid, end, depth + 1, cell_min, cell_max);
        cell_min[split_dim] = saved_min;

        let node = &mut self.nodes[node_id as usize];
        node.left_or_begin = left_id;
        node.right_or_end = right_id;
        node.split_dim = split_dim as u32;
        node.left_max = left_max;
        node.right_min = right_min;
        node.cut_lo = cut_lo;
        node.cut_hi = cut_hi;
        node_id
    }

    fn choose_split(
        &mut self,
        begin: usize,
        end: usize,
        cell_min: &[f64],
        cell_max: &[f64],
    ) -> Option<(usize, f64, f64, usize)> {
        match self.split_rule {
            SplitRule::SlidingMidpoint => {
                self.split_sliding_midpoint(begin, end, cell_min, cell_max)
            }
            SplitRule::Median => self.split_median(begin, end),
        }
    }

    /// Arya–Mount sliding-midpoint split using a single-pass Hoare partition around the cell
    /// midpoint in the common case, falling back to a 3-way slide only when all points fall
    /// on one side of the midpoint.
    fn split_sliding_midpoint(
        &mut self,
        begin: usize,
        end: usize,
        cell_min: &[f64],
        cell_max: &[f64],
    ) -> Option<(usize, f64, f64, usize)> {
        self.flat_axes.fill(false);
        let count = end - begin;

        loop {
            let mut best_dim = usize::MAX;
            let mut best_side = -1.0_f64;
            for d in 0..self.dim {
                if self.flat_axes[d] {
                    continue;
                }
                let side = cell_max[d] - cell_min[d];
                if side > best_side {
                    best_side = side;
                    best_dim = d;
                }
            }
            if best_dim == usize::MAX || best_side <= 0.0 {
                return None;
            }

            let ideal = 0.5 * (cell_min[best_dim] + cell_max[best_dim]);
            let (mid, left_min, left_max, right_min, right_max) =
                self.partition_hoare_midpoint(begin, end, best_dim, ideal);

            if mid > 0 && mid < count {
                // Common case: single pass produced non-empty children with exact tight bounds.
                return Some((best_dim, left_max, right_min, begin + mid));
            }

            let (pt_min, pt_max, cut_val) = if mid == 0 {
                (right_min, right_max, right_min)
            } else {
                (left_min, left_max, left_max)
            };
            if pt_max <= pt_min {
                self.flat_axes[best_dim] = true;
                continue;
            }

            // Rare slide case (all points on one side of `ideal`): slide cut to the nearest
            // extreme coordinate so at least one point lands on each side.
            let (br1, br2, lt_max, gt_min) =
                self.partition_three_way(begin, end, best_dim, cut_val);
            let n_lo = if ideal < pt_min {
                1
            } else if ideal > pt_max {
                count - 1
            } else {
                (count / 2).clamp(br1.max(1), br2.min(count - 1))
            };
            let l_max = if n_lo <= br1 { lt_max } else { cut_val };
            let r_min = if n_lo >= br2 { gt_min } else { cut_val };
            return Some((best_dim, l_max, r_min, begin + n_lo));
        }
    }

    /// Single-pass two-pointer Hoare partition around `ideal` (`< ideal` left, `>= ideal` right),
    /// returning `(mid, left_min, left_max, right_min, right_max)`.
    fn partition_hoare_midpoint(
        &mut self,
        begin: usize,
        end: usize,
        axis: usize,
        ideal: f64,
    ) -> (usize, f64, f64, f64, f64) {
        let slice = &mut self.order[begin..end];
        let raw = self.raw_coords;
        let dim = self.dim;
        let (mut i, mut j) = (0usize, slice.len());
        let mut left_min = f64::INFINITY;
        let mut left_max = f64::NEG_INFINITY;
        let mut right_min = f64::INFINITY;
        let mut right_max = f64::NEG_INFINITY;
        loop {
            let mut vi = 0.0_f64;
            while i < j {
                let v =
                    unsafe { *raw.get_unchecked(*slice.get_unchecked(i) as usize * dim + axis) };
                if v < ideal {
                    if v < left_min {
                        left_min = v;
                    }
                    if v > left_max {
                        left_max = v;
                    }
                    i += 1;
                } else {
                    vi = v;
                    break;
                }
            }
            if i >= j {
                break;
            }
            let mut vj = 0.0_f64;
            while i < j {
                let v = unsafe {
                    *raw.get_unchecked(*slice.get_unchecked(j - 1) as usize * dim + axis)
                };
                if v >= ideal {
                    if v < right_min {
                        right_min = v;
                    }
                    if v > right_max {
                        right_max = v;
                    }
                    j -= 1;
                } else {
                    vj = v;
                    break;
                }
            }
            if i >= j {
                break;
            }
            j -= 1;
            if vi < right_min {
                right_min = vi;
            }
            if vi > right_max {
                right_max = vi;
            }
            if vj < left_min {
                left_min = vj;
            }
            if vj > left_max {
                left_max = vj;
            }
            slice.swap(i, j);
            i += 1;
        }
        (i, left_min, left_max, right_min, right_max)
    }

    fn split_median(&mut self, begin: usize, end: usize) -> Option<(usize, f64, f64, usize)> {
        self.scratch_min.fill(f64::INFINITY);
        self.scratch_max.fill(f64::NEG_INFINITY);
        for &pid in &self.order[begin..end] {
            let row = &self.raw_coords[pid as usize * self.dim..(pid as usize + 1) * self.dim];
            for d in 0..self.dim {
                self.scratch_min[d] = self.scratch_min[d].min(row[d]);
                self.scratch_max[d] = self.scratch_max[d].max(row[d]);
            }
        }
        let (cut_dim, max_spread) = max_spread_axis(&self.scratch_min, &self.scratch_max);
        if max_spread <= 0.0 {
            return None;
        }
        let count = end - begin;
        let n_lo = count / 2;
        let raw = self.raw_coords;
        let dim = self.dim;
        self.order[begin..end].select_nth_unstable_by(n_lo, |&a, &b| {
            let ca = raw[a as usize * dim + cut_dim];
            let cb = raw[b as usize * dim + cut_dim];
            ca.total_cmp(&cb).then_with(|| a.cmp(&b))
        });
        let right_min = self.coord(self.order[begin + n_lo], cut_dim);
        let mut left_max = f64::NEG_INFINITY;
        for &pid in &self.order[begin..begin + n_lo] {
            left_max = left_max.max(self.coord(pid, cut_dim));
        }
        Some((cut_dim, left_max, right_min, begin + n_lo))
    }

    /// Dutch National Flag partition of `order[begin..end]` around `cut_val` on `axis`.
    /// Returns `(br1, br2, lt_max, gt_min)` where `< cut_val` is `0..br1` with max `lt_max`,
    /// `== cut_val` is `br1..br2`, and `> cut_val` is `br2..len` with min `gt_min`.
    fn partition_three_way(
        &mut self,
        begin: usize,
        end: usize,
        axis: usize,
        cut_val: f64,
    ) -> (usize, usize, f64, f64) {
        let slice = &mut self.order[begin..end];
        let raw = self.raw_coords;
        let dim = self.dim;
        let (mut lt, mut i, mut gt) = (0usize, 0usize, slice.len());
        let mut lt_max = f64::NEG_INFINITY;
        let mut gt_min = f64::INFINITY;
        while i < gt {
            let v = unsafe { *raw.get_unchecked(slice[i] as usize * dim + axis) };
            if v < cut_val {
                lt_max = lt_max.max(v);
                slice.swap(lt, i);
                lt += 1;
                i += 1;
            } else if v > cut_val {
                gt_min = gt_min.min(v);
                gt -= 1;
                slice.swap(i, gt);
            } else {
                i += 1;
            }
        }
        (lt, gt, lt_max, gt_min)
    }
}

fn max_spread_axis(tight_min: &[f64], tight_max: &[f64]) -> (usize, f64) {
    let mut best_dim = 0usize;
    let mut best_spread = -1.0_f64;
    for d in 0..tight_min.len() {
        let spread = tight_max[d] - tight_min[d];
        if spread > best_spread {
            best_spread = spread;
            best_dim = d;
        }
    }
    (best_dim, best_spread)
}
