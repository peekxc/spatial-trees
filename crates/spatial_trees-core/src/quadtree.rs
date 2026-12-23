//! Arena-allocated 2D `QuadTree` with in-place quadrant partitioning, exact queries, and cell summaries.

use std::ops::{BitOr, BitOrAssign, Range};
use std::sync::OnceLock;

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

use crate::bounds::{interval_min_gap, point_interval_min_gap};
use crate::inspect::QuadTreeStructure;
use crate::knn_sink::TopKSink;
use crate::parallel::{build_csr_with_scratch, fill_knn_with_scratch, map_with_scratch};
use crate::tree::MetricTree;
use crate::types::{
    CsrGraph, Distance, FlatMatrix, KnnResult, NULL_NODE, NodeId, PointId, TreeError,
    ensure_all_finite, ensure_u32_capacity, err_msg,
};

/// Two-dimensional axis-aligned bounding box supporting `|` union and point inclusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox2D {
    /// Minimum `[x, y]` corner.
    pub min: [f64; 2],
    /// Maximum `[x, y]` corner.
    pub max: [f64; 2],
}

impl BBox2D {
    /// Returns an empty inverted bounding box.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min: [f64::INFINITY, f64::INFINITY],
            max: [f64::NEG_INFINITY, f64::NEG_INFINITY],
        }
    }

    /// Creates a bounding box from explicit lower and upper corners.
    #[inline]
    #[must_use]
    pub const fn new(min: [f64; 2], max: [f64; 2]) -> Self {
        Self { min, max }
    }

    /// Returns the geometric center `[cx, cy]` of the bounding box.
    #[inline]
    #[must_use]
    pub fn center(self) -> [f64; 2] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
        ]
    }

    /// Returns the maximum side length $\max(\Delta x, \Delta y)$.
    #[inline]
    #[must_use]
    pub fn max_side(self) -> f64 {
        (self.max[0] - self.min[0]).max(self.max[1] - self.min[1])
    }

    /// Returns `true` when `pt` lies inside the closed rectangle.
    #[inline]
    #[must_use]
    pub fn contains(self, pt: [f64; 2]) -> bool {
        pt[0] >= self.min[0] && pt[0] <= self.max[0] && pt[1] >= self.min[1] && pt[1] <= self.max[1]
    }

    /// Returns `true` when `self` and `other` intersect (closed overlap).
    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
    }

    /// Returns `true` when `other` is completely contained inside `self`.
    #[inline]
    #[must_use]
    pub fn encloses(self, other: Self) -> bool {
        self.min[0] <= other.min[0]
            && self.max[0] >= other.max[0]
            && self.min[1] <= other.min[1]
            && self.max[1] >= other.max[1]
    }

    /// Squared minimum Euclidean distance from `pt` to this bounding box.
    #[inline]
    #[must_use]
    pub fn min_dist_sq_point(self, pt: [f64; 2]) -> f64 {
        let dx = point_interval_min_gap(pt[0], self.min[0], self.max[0]);
        let dy = point_interval_min_gap(pt[1], self.min[1], self.max[1]);
        dx * dx + dy * dy
    }

    /// Squared maximum Euclidean distance from `pt` to any point in this bounding box.
    #[inline]
    #[must_use]
    pub fn max_dist_sq_point(self, pt: [f64; 2]) -> f64 {
        let dx = (pt[0] - self.min[0]).abs().max((pt[0] - self.max[0]).abs());
        let dy = (pt[1] - self.min[1]).abs().max((pt[1] - self.max[1]).abs());
        dx * dx + dy * dy
    }

    /// Squared minimum Euclidean distance between two bounding boxes.
    #[inline]
    #[must_use]
    pub fn min_dist_sq_bbox(self, other: Self) -> f64 {
        let dx = interval_min_gap(self.min[0], self.max[0], other.min[0], other.max[0]);
        let dy = interval_min_gap(self.min[1], self.max[1], other.min[1], other.max[1]);
        dx * dx + dy * dy
    }

    /// Squared maximum Euclidean distance between two bounding boxes.
    #[inline]
    #[must_use]
    pub fn max_dist_sq_bbox(self, other: Self) -> f64 {
        let dx = (self.max[0] - other.min[0])
            .abs()
            .max((other.max[0] - self.min[0]).abs());
        let dy = (self.max[1] - other.min[1])
            .abs()
            .max((other.max[1] - self.min[1]).abs());
        dx * dx + dy * dy
    }
}

impl BitOr for BBox2D {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self {
            min: [self.min[0].min(rhs.min[0]), self.min[1].min(rhs.min[1])],
            max: [self.max[0].max(rhs.max[0]), self.max[1].max(rhs.max[1])],
        }
    }
}

impl BitOrAssign<[f64; 2]> for BBox2D {
    #[inline]
    fn bitor_assign(&mut self, pt: [f64; 2]) {
        self.min[0] = self.min[0].min(pt[0]);
        self.min[1] = self.min[1].min(pt[1]);
        self.max[0] = self.max[0].max(pt[0]);
        self.max[1] = self.max[1].max(pt[1]);
    }
}

/// Compact 56-byte arena node stored contiguously inside a [`QuadTree`].
///
/// Populated children of an internal node occupy the contiguous slice
/// `first_child..first_child + child_count` (Laine–Karras layout), while `child_mask` records
/// which quadrants in `[SW, SE, NW, NE]` order are present.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadNode {
    /// Tight axis-aligned bounding box enclosing all descendant points.
    pub bbox: BBox2D,
    /// Side length of the subdivision square cell (used by Barnes-Hut MAC).
    pub cell_side: f64,
    /// Start offset into tree-ordered point arrays.
    pub points_begin: u32,
    /// Exclusive end offset into tree-ordered point arrays.
    pub points_end: u32,
    /// Arena index of the first populated child (`NULL_NODE` for leaves).
    pub first_child: NodeId,
    /// Bitmask of populated quadrants (`bit q` set iff quadrant `q` in `[SW, SE, NW, NE]` exists).
    pub child_mask: u8,
    /// Number of populated children (`0` for leaves, `1..=4` for internal nodes).
    pub child_count: u8,
}

impl QuadNode {
    /// Returns `true` when this node has no children.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.child_count == 0
    }

    /// Returns the contiguous range of populated child node IDs (empty for leaves).
    #[inline]
    #[must_use]
    pub fn child_range(&self) -> Range<NodeId> {
        self.first_child..self.first_child + u32::from(self.child_count)
    }

    /// Expands packed children into `[SW, SE, NW, NE]` slots (`NULL_NODE` when absent).
    #[inline]
    #[must_use]
    pub fn children_quadrants(&self) -> [NodeId; 4] {
        let mut out = [NULL_NODE; 4];
        let mut cid = self.first_child;
        for (q, slot) in out.iter_mut().enumerate() {
            if (self.child_mask & (1u8 << q)) != 0 {
                *slot = cid;
                cid += 1;
            }
        }
        out
    }
}

/// Lazy auxiliary arrays materialized on first demand for dual-tree traversals, `parent()`,
/// `furthest_descendant_dist()`, `inv_order()`, and `point_by_id()`.
#[derive(Debug, Clone)]
struct QuadDualAux {
    parent: Vec<NodeId>,
    furthest_descendant_dist: Vec<Distance>,
    inv_order: Vec<PointId>,
}

/// Arena-allocated 2D hierarchical quadtree supporting exact spatial queries, dual-tree
/// traversals, and hierarchical Barnes-Hut kernel summation.
#[derive(Debug)]
pub struct QuadTree {
    leaf_size: usize,
    max_depth: u32,
    n_points: usize,
    height: u32,
    nodes: Vec<QuadNode>,
    /// Lazy parent, `furthest_descendant_dist`, and `inv_order` for dual-tree / Barnes-Hut.
    dual_aux: OnceLock<QuadDualAux>,
    /// Maps tree position `pos` -> caller point ID.
    order: Vec<PointId>,
    /// 2D point coordinates stored in contiguous tree order.
    coords: Vec<[f64; 2]>,
    /// Optional per-point scalar weights stored in contiguous tree order (`None` = all `1.0`).
    weights: Option<Vec<f64>>,
}

impl Clone for QuadTree {
    fn clone(&self) -> Self {
        Self {
            leaf_size: self.leaf_size,
            max_depth: self.max_depth,
            n_points: self.n_points,
            height: self.height,
            nodes: self.nodes.clone(),
            dual_aux: OnceLock::new(),
            order: self.order.clone(),
            coords: self.coords.clone(),
            weights: self.weights.clone(),
        }
    }
}

impl QuadTree {
    /// Constructs a 2D [`QuadTree`] from an `(n, 2)` coordinate view and optional per-point weights.
    #[cfg(feature = "ndarray")]
    pub fn build(
        points: ArrayView2<'_, f64>,
        weights: Option<&[f64]>,
        leaf_size: usize,
        max_depth: u32,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        if dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: dim,
            });
        }
        let raw_coords = crate::types::borrow_array_view(points)?;
        Self::build_validated(&raw_coords, n_points, weights, leaf_size, max_depth)
    }

    /// Constructs a 2D [`QuadTree`] from a flat `(n * 2)` [`FlatMatrix`] without `ndarray`.
    pub fn build_flat(
        points: FlatMatrix<'_>,
        weights: Option<&[f64]>,
        leaf_size: usize,
        max_depth: u32,
    ) -> Result<Self, TreeError> {
        let (n_points, dim) = points.dim();
        if dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: dim,
            });
        }
        ensure_all_finite(points.as_slice(), "points")?;
        Self::build_validated(points.as_slice(), n_points, weights, leaf_size, max_depth)
    }

    fn build_validated(
        raw_coords: &[f64],
        n_points: usize,
        weights: Option<&[f64]>,
        leaf_size: usize,
        max_depth: u32,
    ) -> Result<Self, TreeError> {
        if leaf_size == 0 {
            return Err(TreeError::InvalidParameter(
                "leaf_size must be at least 1".to_string(),
            ));
        }
        if max_depth == 0 {
            return Err(TreeError::InvalidParameter(
                "max_depth must be at least 1".to_string(),
            ));
        }
        ensure_u32_capacity(n_points)?;

        if let Some(w) = weights {
            if w.len() != n_points {
                return Err(TreeError::InvalidParameter(format!(
                    "weights length {} does not match n_points {n_points}",
                    w.len()
                )));
            }
            ensure_all_finite(w, "weights")?;
        }

        if n_points == 0 {
            return Ok(Self {
                leaf_size,
                max_depth,
                n_points: 0,
                height: 0,
                nodes: Vec::new(),
                dual_aux: OnceLock::new(),
                order: Vec::new(),
                coords: Vec::new(),
                weights: weights.map(|_| Vec::new()),
            });
        }

        let mut root_bbox = BBox2D::empty();
        for i in 0..n_points {
            root_bbox |= [raw_coords[2 * i], raw_coords[2 * i + 1]];
        }
        let root_center = root_bbox.center();
        let root_side = root_bbox.max_side();

        let mut nodes = Vec::with_capacity((n_points / leaf_size.max(1)) * 2 + 4);
        nodes.push(QuadNode {
            bbox: root_bbox,
            cell_side: root_side,
            points_begin: 0,
            points_end: n_points as u32,
            first_child: NULL_NODE,
            child_mask: 0,
            child_count: 0,
        });

        let mut builder = QuadBuilder {
            raw_coords,
            leaf_size,
            max_depth,
            height: 0,
            order: (0..n_points as PointId).collect(),
            nodes,
        };
        let _ = builder.build_into(0, 0, n_points, 0, 0, root_center, root_side);
        Ok(builder.finish(weights))
    }

    #[inline]
    fn dual_aux(&self) -> &QuadDualAux {
        if let Some(aux) = self.dual_aux.get() {
            return aux;
        }
        self.init_dual_aux()
    }

    #[cold]
    #[inline(never)]
    fn init_dual_aux(&self) -> &QuadDualAux {
        self.dual_aux.get_or_init(|| self.compute_dual_aux())
    }

    fn compute_dual_aux(&self) -> QuadDualAux {
        let n_nodes = self.nodes.len();
        let mut parent = vec![NULL_NODE; n_nodes];
        let mut furthest_descendant_dist = vec![0.0_f64; n_nodes];
        let mut inv_order = vec![0 as PointId; self.n_points];
        for (pos, &pid) in self.order.iter().enumerate() {
            inv_order[pid as usize] = pos as PointId;
        }
        if n_nodes == 0 {
            return QuadDualAux {
                parent,
                furthest_descendant_dist,
                inv_order,
            };
        }

        let mut postorder = Vec::with_capacity(n_nodes);
        let mut stack = Vec::with_capacity(n_nodes.min(128));
        stack.push(0u32);
        while let Some(u) = stack.pop() {
            postorder.push(u);
            let node = self.nodes[u as usize];
            for cid in node.child_range() {
                parent[cid as usize] = u;
                stack.push(cid);
            }
        }
        postorder.reverse();

        for &nid in &postorder {
            let node = self.nodes[nid as usize];
            let center = node.bbox.center();
            if node.is_leaf() {
                let mut max_d2 = 0.0_f64;
                for &pt in &self.coords[node.points_begin as usize..node.points_end as usize] {
                    max_d2 = max_d2.max(dist_sq_2d(center, pt));
                }
                furthest_descendant_dist[nid as usize] = max_d2.sqrt();
            } else {
                let half_diag = node.bbox.max_dist_sq_point(center).sqrt();
                let mut via_children = 0.0_f64;
                for cid in node.child_range() {
                    let cn = self.nodes[cid as usize];
                    let d_cc = dist_sq_2d(center, cn.bbox.center()).sqrt();
                    via_children = via_children.max(d_cc + furthest_descendant_dist[cid as usize]);
                }
                furthest_descendant_dist[nid as usize] = half_diag.min(via_children);
            }
        }

        QuadDualAux {
            parent,
            furthest_descendant_dist,
            inv_order,
        }
    }

    /// Returns the configured leaf bucket capacity.
    #[inline]
    #[must_use]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Returns the configured maximum subdivision depth.
    #[inline]
    #[must_use]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Returns the realized maximum depth of this quadtree.
    #[inline]
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the flat arena slice of [`QuadNode`]s.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[QuadNode] {
        &self.nodes
    }

    /// Returns the tree-ordered point coordinates slice.
    #[inline]
    #[must_use]
    pub fn tree_coords(&self) -> &[[f64; 2]] {
        &self.coords
    }

    /// Returns the optional tree-ordered point weights slice (`None` when all weights are `1.0`).
    #[inline]
    #[must_use]
    pub fn tree_weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Returns the tree-position -> caller-point-ID permutation slice.
    #[inline]
    #[must_use]
    pub fn order(&self) -> &[PointId] {
        &self.order
    }

    /// Returns the caller-point-ID -> tree-position inverse permutation slice (computed lazily).
    #[inline]
    #[must_use]
    pub fn inv_order(&self) -> &[PointId] {
        &self.dual_aux().inv_order
    }

    /// Returns the 2D coordinates of caller point `id`.
    #[inline]
    #[must_use]
    pub fn point_by_id(&self, id: PointId) -> [f64; 2] {
        self.coords[self.dual_aux().inv_order[id as usize] as usize]
    }

    /// Returns the root tight bounding box `(min, max)`, or `None` when empty.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Option<([f64; 2], [f64; 2])> {
        self.nodes.first().map(|r| (r.bbox.min, r.bbox.max))
    }

    /// Materializes caller-ordered flat coordinates `(n_points * 2)` and weights `(n_points)`.
    #[must_use]
    pub fn points_and_weights_caller_order(&self) -> (Vec<f64>, Vec<f64>) {
        let mut points = vec![0.0_f64; self.n_points * 2];
        let mut weights = vec![1.0_f64; self.n_points];
        match &self.weights {
            Some(tw) => {
                for (pos, &pid) in self.order.iter().enumerate() {
                    let p = self.coords[pos];
                    points[pid as usize * 2] = p[0];
                    points[pid as usize * 2 + 1] = p[1];
                    weights[pid as usize] = tw[pos];
                }
            }
            None => {
                for (pos, &pid) in self.order.iter().enumerate() {
                    let p = self.coords[pos];
                    points[pid as usize * 2] = p[0];
                    points[pid as usize * 2 + 1] = p[1];
                }
            }
        }
        (points, weights)
    }

    /// Counts reference points within closed Euclidean disk `radius` for each query row
    /// using whole-box acceptance without materializing CSR neighbor arrays.
    #[cfg(feature = "ndarray")]
    pub fn count_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.count_radius_slice(&q_coords, m, radius)
    }

    /// Counts reference points within closed Euclidean disk `radius` over a [`FlatMatrix`].
    pub fn count_radius_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        ensure_all_finite(queries.as_slice(), "queries")?;
        self.count_radius_slice(queries.as_slice(), m, radius)
    }

    fn count_radius_slice(
        &self,
        q_coords: &[f64],
        m: usize,
        radius: Distance,
    ) -> Result<Vec<usize>, TreeError> {
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "radius must be non-negative and non-NaN",
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        if m == 0 || self.n_points == 0 {
            return Ok(vec![0; m]);
        }
        let r_sq = if radius.is_infinite() {
            f64::INFINITY
        } else {
            radius * radius
        };
        let counts = map_with_scratch(
            m,
            || Vec::<NodeId>::with_capacity(64),
            |stack, qi| {
                let q = [q_coords[2 * qi], q_coords[2 * qi + 1]];
                stack.clear();
                stack.push(0);
                let mut cnt = 0usize;
                while let Some(nid) = stack.pop() {
                    let node = self.nodes[nid as usize];
                    if node.bbox.min_dist_sq_point(q) > r_sq {
                        continue;
                    }
                    if node.bbox.max_dist_sq_point(q) <= r_sq {
                        cnt += (node.points_end - node.points_begin) as usize;
                        continue;
                    }
                    if node.is_leaf() {
                        for &pt in
                            &self.coords[node.points_begin as usize..node.points_end as usize]
                        {
                            if dist_sq_2d(q, pt) <= r_sq {
                                cnt += 1;
                            }
                        }
                    } else {
                        for cid in node.child_range() {
                            stack.push(cid);
                        }
                    }
                }
                cnt
            },
        );
        Ok(counts)
    }

    /// Returns all caller point IDs contained in the closed axis-aligned rectangle `[min, max]`.
    pub fn query_box(&self, min: [f64; 2], max: [f64; 2]) -> Result<Vec<PointId>, TreeError> {
        ensure_all_finite(&min, "box min")?;
        ensure_all_finite(&max, "box max")?;
        if min[0] > max[0] || min[1] > max[1] {
            return Err(TreeError::InvalidParameter(
                "query_box requires min[d] <= max[d] along both axes".to_string(),
            ));
        }
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }
        let query = BBox2D::new(min, max);
        let mut hits = Vec::new();
        let mut stack = vec![0u32];
        while let Some(nid) = stack.pop() {
            let node = self.nodes[nid as usize];
            if !node.bbox.intersects(query) {
                continue;
            }
            if query.encloses(node.bbox) {
                hits.extend_from_slice(
                    &self.order[node.points_begin as usize..node.points_end as usize],
                );
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    if query.contains(self.coords[pos]) {
                        hits.push(self.order[pos]);
                    }
                }
            } else {
                for cid in node.child_range() {
                    stack.push(cid);
                }
            }
        }
        hits.sort_unstable();
        Ok(hits)
    }

    /// Computes exact 2D Euclidean $k$-nearest neighbors for every row of `queries`.
    #[cfg(feature = "ndarray")]
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.query_knn_slice(&q_coords, m, k)
    }

    /// Computes exact 2D Euclidean $k$-nearest neighbors over a [`FlatMatrix`].
    pub fn query_knn_flat(
        &self,
        queries: FlatMatrix<'_>,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        ensure_all_finite(queries.as_slice(), "queries")?;
        self.query_knn_slice(queries.as_slice(), m, k)
    }

    fn query_knn_slice(
        &self,
        q_coords: &[f64],
        m: usize,
        k: usize,
    ) -> Result<KnnResult, TreeError> {
        let k_eff = k.min(self.n_points);
        if m == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(m, k_eff));
        }

        let (indices, distances) = fill_knn_with_scratch(
            m,
            k_eff,
            || {
                (
                    TopKSink::new(k_eff),
                    Vec::<(NodeId, f64)>::with_capacity(64),
                    [(NULL_NODE, 0.0); 4],
                )
            },
            |(sink, stack, cands), qi, idx_row, dist_row| {
                self.knn_single([q_coords[2 * qi], q_coords[2 * qi + 1]], sink, stack, cands);
                sink.write_sorted_with(|d_sq| d_sq.max(0.0).sqrt(), idx_row, dist_row);
            },
        );

        Ok(KnnResult {
            num_queries: m,
            k: k_eff,
            indices,
            distances,
        })
    }

    /// Computes all 2D neighbors within closed Euclidean radius `radius` ($d(q, x) \le r$).
    #[cfg(feature = "ndarray")]
    pub fn query_radius(
        &self,
        queries: ArrayView2<'_, f64>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.query_radius_slice(&q_coords, m, radius)
    }

    /// Computes all 2D neighbors within closed Euclidean radius `radius` over a [`FlatMatrix`].
    pub fn query_radius_flat(
        &self,
        queries: FlatMatrix<'_>,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        let (m, q_dim) = queries.dim();
        if q_dim != 2 {
            return Err(TreeError::DimensionMismatch {
                expected: 2,
                actual: q_dim,
            });
        }
        ensure_all_finite(queries.as_slice(), "queries")?;
        self.query_radius_slice(queries.as_slice(), m, radius)
    }

    fn query_radius_slice(
        &self,
        q_coords: &[f64],
        m: usize,
        radius: Distance,
    ) -> Result<CsrGraph, TreeError> {
        if radius.is_nan() || radius < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "radius must be non-negative and non-NaN",
                "radius must be non-negative and non-NaN, got {radius}"
            )));
        }
        if m == 0 || self.n_points == 0 {
            return Ok(CsrGraph::empty(m));
        }

        let r_sq = if radius.is_infinite() {
            f64::INFINITY
        } else {
            radius * radius
        };
        Ok(build_csr_with_scratch(
            m,
            || Vec::<NodeId>::with_capacity(64),
            |stack, qi, hits| {
                self.radius_single([q_coords[2 * qi], q_coords[2 * qi + 1]], r_sq, stack, hits);
            },
        ))
    }

    /// Exports a read-only structural snapshot for visualization and notebook inspection.
    #[must_use]
    pub fn structure(&self) -> QuadTreeStructure {
        let n_nodes = self.nodes.len();
        let mut children = Vec::with_capacity(n_nodes * 4);
        let mut parent = vec![NULL_NODE; n_nodes];
        let mut depth = vec![0u32; n_nodes];
        let mut counts = Vec::with_capacity(n_nodes);
        let mut cell_centers = vec![0.0_f64; n_nodes * 2];
        let mut cell_sides = Vec::with_capacity(n_nodes);
        let mut total_weight = vec![0.0_f64; n_nodes];
        let mut centroids = vec![0.0_f64; n_nodes * 2];

        for node in &self.nodes {
            children.extend_from_slice(&node.children_quadrants());
            counts.push(node.points_end - node.points_begin);
            cell_sides.push(node.cell_side);
        }

        if n_nodes > 0 {
            // Reconstruct exact dyadic subdivision cell centers top-down (replaying any
            // Har-Peled single-quadrant compression steps) so quadrant routing in `structure()`
            // matches `QuadBuilder::build_into` bit-for-bit.
            let root_c = self.nodes[0].bbox.center();
            cell_centers[0] = root_c[0];
            cell_centers[1] = root_c[1];

            let mut postorder = Vec::with_capacity(n_nodes);
            let mut stack = Vec::with_capacity(n_nodes.min(128));
            stack.push(0u32);
            while let Some(u) = stack.pop() {
                postorder.push(u);
                let u_idx = u as usize;
                let u_node = self.nodes[u_idx];
                let nd = depth[u_idx] + 1;
                let ux = cell_centers[2 * u_idx];
                let uy = cell_centers[2 * u_idx + 1];
                let u_side = u_node.cell_side;
                let u_quarter = 0.25 * u_side;
                let u_half = 0.5 * u_side;
                let mut cid = u_node.first_child;
                for q in 0..4u8 {
                    if (u_node.child_mask & (1u8 << q)) == 0 {
                        continue;
                    }
                    let c_idx = cid as usize;
                    let c_node = self.nodes[c_idx];
                    parent[c_idx] = u;
                    depth[c_idx] = nd;

                    let mut cx = if (q & 1) != 0 {
                        ux + u_quarter
                    } else {
                        ux - u_quarter
                    };
                    let mut cy = if (q & 2) != 0 {
                        uy + u_quarter
                    } else {
                        uy - u_quarter
                    };
                    if c_node.cell_side > 0.0 {
                        (cx, cy, _, _) = snap_dyadic_cell(
                            cx,
                            cy,
                            u_half,
                            c_node.bbox,
                            0,
                            u32::MAX,
                            c_node.cell_side,
                        );
                    } else {
                        let bc = c_node.bbox.center();
                        cx = bc[0];
                        cy = bc[1];
                    }
                    cell_centers[2 * c_idx] = cx;
                    cell_centers[2 * c_idx + 1] = cy;

                    stack.push(cid);
                    cid += 1;
                }
            }
            postorder.reverse();

            let mut wx_acc = vec![0.0_f64; n_nodes];
            let mut wy_acc = vec![0.0_f64; n_nodes];
            for &nid in &postorder {
                let idx = nid as usize;
                let node = self.nodes[idx];
                let (mut tw, mut wx, mut wy) = (0.0_f64, 0.0_f64, 0.0_f64);
                if node.is_leaf() {
                    let begin = node.points_begin as usize;
                    let end = node.points_end as usize;
                    match &self.weights {
                        Some(weights) => {
                            for pos in begin..end {
                                let p = self.coords[pos];
                                let w = weights[pos];
                                tw += w;
                                wx += w * p[0];
                                wy += w * p[1];
                            }
                        }
                        None => {
                            tw = (end - begin) as f64;
                            for &p in &self.coords[begin..end] {
                                wx += p[0];
                                wy += p[1];
                            }
                        }
                    }
                } else {
                    for cid in node.child_range() {
                        let c = cid as usize;
                        tw += total_weight[c];
                        wx += wx_acc[c];
                        wy += wy_acc[c];
                    }
                }
                total_weight[idx] = tw;
                wx_acc[idx] = wx;
                wy_acc[idx] = wy;
                let c = if tw.abs() > 0.0 {
                    [wx / tw, wy / tw]
                } else {
                    node.bbox.center()
                };
                centroids[2 * idx] = c[0];
                centroids[2 * idx + 1] = c[1];
            }
        }

        let (points, weights) = self.points_and_weights_caller_order();

        QuadTreeStructure {
            n_points: self.n_points,
            n_nodes,
            height: self.height,
            children,
            parent,
            depth,
            counts,
            cell_centers,
            cell_sides,
            total_weight,
            centroids,
            points,
            weights,
        }
    }

    fn knn_single(
        &self,
        q: [f64; 2],
        sink: &mut TopKSink,
        stack: &mut Vec<(NodeId, f64)>,
        cands: &mut [(NodeId, f64); 4],
    ) {
        sink.reset();
        stack.clear();
        stack.push((0, self.nodes[0].bbox.min_dist_sq_point(q)));

        while let Some((nid, lb)) = stack.pop() {
            if lb > sink.bound() {
                continue;
            }
            let node = self.nodes[nid as usize];
            if node.is_leaf() {
                let mut worst = sink.bound();
                for pos in node.points_begin as usize..node.points_end as usize {
                    let d2 = dist_sq_2d(q, self.coords[pos]);
                    if d2 <= worst {
                        sink.push(d2, self.order[pos]);
                        worst = sink.bound();
                    }
                }
                continue;
            }

            let cur_bound = sink.bound();
            let mut n_c = 0usize;
            for cid in node.child_range() {
                let clb = self.nodes[cid as usize].bbox.min_dist_sq_point(q);
                if clb <= cur_bound {
                    cands[n_c] = (cid, clb);
                    n_c += 1;
                }
            }
            // Insertion sort <= 4 children descending so nearest child is popped first.
            for i in 1..n_c {
                let key = cands[i];
                let mut j = i;
                while j > 0 && cands[j - 1].1 < key.1 {
                    cands[j] = cands[j - 1];
                    j -= 1;
                }
                cands[j] = key;
            }
            for &(cid, clb) in &cands[..n_c] {
                stack.push((cid, clb));
            }
        }
    }

    fn radius_single(
        &self,
        q: [f64; 2],
        r_sq: f64,
        stack: &mut Vec<NodeId>,
        hits: &mut Vec<(Distance, PointId)>,
    ) {
        stack.clear();
        stack.push(0);
        while let Some(nid) = stack.pop() {
            let node = self.nodes[nid as usize];
            if node.bbox.min_dist_sq_point(q) > r_sq {
                continue;
            }
            if node.bbox.max_dist_sq_point(q) <= r_sq {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let d = dist_sq_2d(q, self.coords[pos]).sqrt();
                    hits.push((d, self.order[pos]));
                }
                continue;
            }
            if node.is_leaf() {
                for pos in node.points_begin as usize..node.points_end as usize {
                    let d2 = dist_sq_2d(q, self.coords[pos]);
                    if d2 <= r_sq {
                        hits.push((d2.sqrt(), self.order[pos]));
                    }
                }
            } else {
                for cid in node.child_range() {
                    stack.push(cid);
                }
            }
        }
    }
}

impl MetricTree for QuadTree {
    #[inline]
    fn root(&self) -> NodeId {
        if self.nodes.is_empty() { NULL_NODE } else { 0 }
    }

    #[inline]
    fn parent(&self, node: NodeId) -> NodeId {
        self.dual_aux().parent[node as usize]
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
        2
    }

    #[inline]
    fn is_leaf(&self, node: NodeId) -> bool {
        self.nodes[node as usize].is_leaf()
    }

    #[inline]
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>) {
        for cid in self.nodes[node as usize].child_range() {
            out.push(cid);
        }
    }

    #[inline]
    fn point_slice(&self, node: NodeId) -> &[PointId] {
        let n = self.nodes[node as usize];
        &self.order[n.points_begin as usize..n.points_end as usize]
    }

    #[inline]
    fn num_descendants(&self, node: NodeId) -> usize {
        let n = self.nodes[node as usize];
        (n.points_end - n.points_begin) as usize
    }

    #[inline]
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
        self.dual_aux().furthest_descendant_dist[node as usize]
    }

    #[inline]
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        dist_sq_2d(self.point_by_id(self_pt), other.point_by_id(other_pt)).sqrt()
    }

    #[inline]
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.nodes[self_node as usize]
            .bbox
            .min_dist_sq_bbox(other.nodes[other_node as usize].bbox)
            .sqrt()
    }

    #[inline]
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.nodes[self_node as usize]
            .bbox
            .max_dist_sq_bbox(other.nodes[other_node as usize].bbox)
            .sqrt()
    }

    #[inline]
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance {
        self.nodes[node as usize]
            .bbox
            .min_dist_sq_point([point[0], point[1]])
            .sqrt()
    }

    #[inline]
    fn raw_point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        dist_sq_2d(self.point_by_id(self_pt), other.point_by_id(other_pt))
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
        let q_pos = self.nodes[self_node as usize].points_begin as usize + self_offset;
        let r_pos = other.nodes[other_node as usize].points_begin as usize + other_offset;
        dist_sq_2d(self.coords[q_pos], other.coords[r_pos])
    }

    #[inline]
    fn raw_min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.nodes[self_node as usize]
            .bbox
            .min_dist_sq_bbox(other.nodes[other_node as usize].bbox)
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw.max(0.0).sqrt()
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        if dist.is_infinite() {
            f64::INFINITY
        } else {
            dist * dist
        }
    }
}

struct QuadBuilder<'a> {
    raw_coords: &'a [f64],
    leaf_size: usize,
    max_depth: u32,
    height: u32,
    order: Vec<PointId>,
    nodes: Vec<QuadNode>,
}

impl<'a> QuadBuilder<'a> {
    #[inline]
    fn pt(&self, pid: PointId) -> [f64; 2] {
        let i = pid as usize * 2;
        [self.raw_coords[i], self.raw_coords[i + 1]]
    }

    #[inline]
    fn slice_bbox(&self, begin: usize, end: usize) -> BBox2D {
        let mut bbox = BBox2D::empty();
        for &pid in &self.order[begin..end] {
            bbox |= self.pt(pid);
        }
        bbox
    }

    /// Partitions `order[begin..end]` in-place around `(cx, cy)` into `[SW, SE, NW, NE]`.
    #[inline]
    fn partition_quadrants(
        &mut self,
        begin: usize,
        end: usize,
        cx: f64,
        cy: f64,
        side: f64,
    ) -> [(usize, usize, [f64; 2]); 4] {
        let raw = self.raw_coords;
        let split_y = begin
            + partition_in_place(&mut self.order[begin..end], |&id| {
                raw[id as usize * 2 + 1] < cy
            });
        let split_x_lo = begin
            + partition_in_place(&mut self.order[begin..split_y], |&id| {
                raw[id as usize * 2] < cx
            });
        let split_x_hi = split_y
            + partition_in_place(&mut self.order[split_y..end], |&id| {
                raw[id as usize * 2] < cx
            });
        let quarter = 0.25 * side;
        [
            (begin, split_x_lo, [cx - quarter, cy - quarter]), // SW
            (split_x_lo, split_y, [cx + quarter, cy - quarter]), // SE
            (split_y, split_x_hi, [cx - quarter, cy + quarter]), // NW
            (split_x_hi, end, [cx + quarter, cy + quarter]),   // NE
        ]
    }

    /// Populates pre-allocated arena slot `node_id` using Har-Peled single-child chain
    /// compression and Laine–Karras contiguous sibling allocation. Returns the node's tight bbox.
    #[allow(clippy::too_many_arguments)]
    fn build_into(
        &mut self,
        node_id: NodeId,
        begin: usize,
        end: usize,
        tree_depth: u32,
        level: u32,
        cell_center: [f64; 2],
        cell_side: f64,
    ) -> BBox2D {
        self.height = self.height.max(tree_depth);
        let count = end - begin;

        if count <= self.leaf_size || level >= self.max_depth || cell_side <= 0.0 {
            let bbox = self.slice_bbox(begin, end);
            self.nodes[node_id as usize] = QuadNode {
                bbox,
                cell_side,
                points_begin: begin as u32,
                points_end: end as u32,
                first_child: NULL_NODE,
                child_mask: 0,
                child_count: 0,
            };
            return bbox;
        }

        let (mut cx, mut cy) = (cell_center[0], cell_center[1]);
        let mut side = cell_side;
        let mut cur_level = level;
        let mut ranges = self.partition_quadrants(begin, end, cx, cy, side);
        let mut non_empty = ranges.iter().filter(|&&(lo, hi, _)| lo < hi).count();

        // Har-Peled compressed quadtree step: collapse empty 1-child chains in O(1) per dyadic
        // level without emitting wrapper nodes, guaranteeing linear node count on clustered data.
        if non_empty <= 1 {
            let bbox = self.slice_bbox(begin, end);
            if bbox.min == bbox.max {
                self.nodes[node_id as usize] = QuadNode {
                    bbox,
                    cell_side: 0.0,
                    points_begin: begin as u32,
                    points_end: end as u32,
                    first_child: NULL_NODE,
                    child_mask: 0,
                    child_count: 0,
                };
                return bbox;
            }
            let (scx, scy, sside, slevel) =
                snap_dyadic_cell(cx, cy, side, bbox, cur_level, self.max_depth, 0.0);
            cx = scx;
            cy = scy;
            side = sside;
            cur_level = slevel;
            let straddles =
                (bbox.min[0] < cx && bbox.max[0] >= cx) || (bbox.min[1] < cy && bbox.max[1] >= cy);
            if !straddles || cur_level >= self.max_depth || side <= 0.0 {
                self.nodes[node_id as usize] = QuadNode {
                    bbox,
                    cell_side: side,
                    points_begin: begin as u32,
                    points_end: end as u32,
                    first_child: NULL_NODE,
                    child_mask: 0,
                    child_count: 0,
                };
                return bbox;
            }
            ranges = self.partition_quadrants(begin, end, cx, cy, side);
            non_empty = ranges.iter().filter(|&&(lo, hi, _)| lo < hi).count();
            if non_empty <= 1 {
                self.nodes[node_id as usize] = QuadNode {
                    bbox,
                    cell_side: side,
                    points_begin: begin as u32,
                    points_end: end as u32,
                    first_child: NULL_NODE,
                    child_mask: 0,
                    child_count: 0,
                };
                return bbox;
            }
        }

        // Laine–Karras layout: reserve all non-empty children contiguously before recursing so
        // sibling nodes share adjacent L1 cache lines during traversal.
        let first_child = self.nodes.len() as NodeId;
        let mut child_mask = 0u8;
        let mut active = [(0usize, 0usize, [0.0_f64; 2]); 4];
        let mut child_count = 0usize;
        for (q_idx, &(lo, hi, q_center)) in ranges.iter().enumerate() {
            if lo < hi {
                child_mask |= 1u8 << q_idx;
                active[child_count] = (lo, hi, q_center);
                child_count += 1;
            }
        }
        let placeholder = QuadNode {
            bbox: BBox2D::empty(),
            cell_side: 0.0,
            points_begin: 0,
            points_end: 0,
            first_child: NULL_NODE,
            child_mask: 0,
            child_count: 0,
        };
        for _ in 0..child_count {
            self.nodes.push(placeholder);
        }

        let half = 0.5 * side;
        let mut bbox = BBox2D::empty();
        for (k, &(lo, hi, q_center)) in active[..child_count].iter().enumerate() {
            let cid = first_child + k as NodeId;
            let cb = self.build_into(cid, lo, hi, tree_depth + 1, cur_level + 1, q_center, half);
            bbox = bbox | cb;
        }

        self.nodes[node_id as usize] = QuadNode {
            bbox,
            cell_side: side,
            points_begin: begin as u32,
            points_end: end as u32,
            first_child,
            child_mask,
            child_count: child_count as u8,
        };
        bbox
    }

    fn finish(self, raw_weights: Option<&[f64]>) -> QuadTree {
        let n_points = self.order.len();
        let mut coords = Vec::with_capacity(n_points);
        for &pid in &self.order {
            let i = pid as usize * 2;
            coords.push([self.raw_coords[i], self.raw_coords[i + 1]]);
        }
        let weights = raw_weights.map(|rw| {
            let mut tw = Vec::with_capacity(n_points);
            for &pid in &self.order {
                tw.push(rw[pid as usize]);
            }
            tw
        });
        QuadTree {
            leaf_size: self.leaf_size,
            max_depth: self.max_depth,
            n_points,
            height: self.height,
            nodes: self.nodes,
            dual_aux: OnceLock::new(),
            order: self.order,
            coords,
            weights,
        }
    }
}

/// Shared Har-Peled dyadic cell snapping helper used by both [`QuadBuilder::build_into`] and
/// [`QuadTree::structure`]. Stops once `bbox` straddles `(cx, cy)`, `level == max_depth`, or
/// `side <= stop_side`.
fn snap_dyadic_cell(
    mut cx: f64,
    mut cy: f64,
    mut side: f64,
    bbox: BBox2D,
    mut level: u32,
    max_depth: u32,
    stop_side: f64,
) -> (f64, f64, f64, u32) {
    while level < max_depth && side > stop_side {
        if stop_side == 0.0
            && ((bbox.min[0] < cx && bbox.max[0] >= cx) || (bbox.min[1] < cy && bbox.max[1] >= cy))
        {
            break;
        }
        let quarter = 0.25 * side;
        let next_cx = if bbox.min[0] >= cx {
            cx + quarter
        } else {
            cx - quarter
        };
        let next_cy = if bbox.min[1] >= cy {
            cy + quarter
        } else {
            cy - quarter
        };
        let next_side = 0.5 * side;
        if next_side == side || (next_cx == cx && next_cy == cy) {
            break;
        }
        cx = next_cx;
        cy = next_cy;
        side = next_side;
        level += 1;
    }
    (cx, cy, side, level)
}

/// Partition `slice` in place so all elements satisfying `pred` precede those that do not.
pub(crate) fn partition_in_place<T, P>(slice: &mut [T], mut pred: P) -> usize
where
    P: FnMut(&T) -> bool,
{
    let mut left = 0usize;
    let mut right = slice.len();
    while left < right {
        if pred(&slice[left]) {
            left += 1;
        } else {
            right -= 1;
            slice.swap(left, right);
        }
    }
    left
}

#[inline]
fn dist_sq_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

#[cfg(test)]
mod size_tests {
    use super::QuadNode;

    #[test]
    fn quad_node_is_56_bytes() {
        assert_eq!(std::mem::size_of::<QuadNode>(), 56);
    }
}
