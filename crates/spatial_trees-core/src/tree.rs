//! Core `MetricTree` trait unifying spatial and metric trees for single-tree and dual-tree traversals.

use crate::types::{Distance, NodeId, PointId};

/// Generic spatial/metric tree abstraction following the Curtin–March–Ram–Gray dual-tree model.
///
/// Concrete spatial trees (`KdTree`, `CoverTree`, `QuadTree`) implement this trait once,
/// exposing arena node topology, contiguous permuted point slices, and exact geometric
/// lower/upper distance bounds so dual-tree algorithms (`knn`, `radius_graph`, `mst`) run
/// uniformly across all trees.
pub trait MetricTree: Sync {
    /// Returns the root node identifier, or [`crate::types::NULL_NODE`] when the tree is empty.
    fn root(&self) -> NodeId;

    /// Returns the parent node identifier of `node`, or [`crate::types::NULL_NODE`] for the root.
    fn parent(&self, node: NodeId) -> NodeId;

    /// Returns the total number of indexed points.
    fn num_points(&self) -> usize;

    /// Returns the total number of arena nodes in the tree.
    fn num_nodes(&self) -> usize;

    /// Returns the ambient coordinate dimensionality (0 for non-coordinate precomputed spaces).
    fn dim(&self) -> usize;

    /// Returns `true` if `node` has no children.
    fn is_leaf(&self, node: NodeId) -> bool;

    /// Appends the direct child node identifiers of `node` into `out` (in traversal order).
    fn children(&self, node: NodeId, out: &mut Vec<NodeId>);

    /// Returns the contiguous slice of caller point identifiers owned by `node`'s subtree.
    fn point_slice(&self, node: NodeId) -> &[PointId];

    /// Returns the number of points contained in `node`'s subtree.
    #[inline]
    fn num_descendants(&self, node: NodeId) -> usize {
        self.point_slice(node).len()
    }

    /// Returns the cached maximum distance from `node`'s representative center to any descendant point.
    fn furthest_descendant_dist(&self, node: NodeId) -> Distance;

    /// Exact distance between caller point `p` in `self` and caller point `q` in `other`.
    fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance;

    /// Exact lower bound between any point in `self_node` and any point in `other_node`.
    fn min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance;

    /// Exact upper bound between any point in `self_node` and any point in `other_node`.
    fn max_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance;

    /// Exact lower bound from `node` to an external query point slice.
    fn min_distance_point(&self, node: NodeId, point: &[f64]) -> Distance;

    /// Non-negative monotone proxy for `point_distance` (e.g., squared Euclidean distance).
    #[inline]
    fn raw_point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
        self.point_distance(self_pt, other, other_pt)
    }

    /// Monotone proxy distance between leaf points identified by `(node, local_offset, point_id)`.
    ///
    /// Trees storing coordinates in contiguous tree leaf order override this to bypass
    /// `PointId -> tree_pos` indirection inside dual-tree leaf loops.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn raw_point_distance_at_leaf_pos(
        &self,
        self_node: NodeId,
        self_offset: usize,
        self_pt: PointId,
        other: &Self,
        other_node: NodeId,
        other_offset: usize,
        other_pt: PointId,
    ) -> Distance {
        let _ = (self_node, self_offset, other_node, other_offset);
        self.raw_point_distance(self_pt, other, other_pt)
    }

    /// Non-negative monotone proxy for `min_distance` (e.g., squared AABB distance).
    #[inline]
    fn raw_min_distance(&self, self_node: NodeId, other: &Self, other_node: NodeId) -> Distance {
        self.min_distance(self_node, other, other_node)
    }

    /// Converts a raw proxy distance back into the exact metric distance.
    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw
    }

    /// Converts an exact metric distance into its raw proxy equivalent.
    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        dist
    }

    /// Optional specialized leaf-pair kernel for Dual-Tree Borůvka MST.
    ///
    /// Returns `Some(base_cases)` if handled directly over contiguous leaf coordinates, or
    /// `None` to fall back to the generic `point_slice` loop.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn boruvka_eval_leaf_pair(
        &self,
        _q_node: NodeId,
        _r_node: NodeId,
        _dsu: &crate::dsu::DisjointSet,
        _node_comp: &[u32],
        _comp_best_dist: &mut [Distance],
        _comp_best_edge: &mut [[PointId; 2]],
        _core_raw: Option<&[Distance]>,
    ) -> Option<u64> {
        None
    }
}

/// Pairwise distance kernel over a [`MetricTree`] supplying exact point distances and
/// sound node-to-node lower bounds.
///
/// Decoupling this trait from dual-tree algorithms lets Dual-Tree Borůvka run uniformly
/// over standard tree metrics ([`BaseTreeMetric`]), density-adjusted metrics (such as
/// mutual reachability), or caller-defined weighted metrics without hardcoding any
/// specific distance formula inside the spanning-tree solver.
pub trait TreeMetric<T: MetricTree>: Sync {
    /// Returns the exact symmetric distance between caller point IDs `p` and `q` in `tree`.
    ///
    /// Monotone proxy for `point_distance` used inside order-only traversals such as Borůvka MST.
    fn raw_point_distance(&self, tree: &T, p: PointId, q: PointId) -> Distance;

    /// Monotone proxy distance using contiguous leaf offsets when available.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn raw_point_distance_at_leaf_pos(
        &self,
        tree: &T,
        q_node: NodeId,
        q_offset: usize,
        p: PointId,
        r_node: NodeId,
        r_offset: usize,
        q: PointId,
    ) -> Distance {
        let _ = (q_node, q_offset, r_node, r_offset);
        self.raw_point_distance(tree, p, q)
    }

    /// Returns a sound lower bound on `point_distance(tree, p, q)` for all `p` in `q_node`
    /// and `q` in `r_node`.
    ///
    /// Monotone proxy for `min_node_distance`.
    fn raw_min_node_distance(&self, tree: &T, q_node: NodeId, r_node: NodeId) -> Distance;

    /// Converts a raw proxy distance produced by this `TreeMetric` into an exact metric distance.
    #[inline]
    fn finalize_distance(&self, _tree: &T, raw: Distance) -> Distance {
        raw
    }

    /// Optional specialized leaf-pair kernel for Dual-Tree Borůvka MST.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn boruvka_leaf_fast_path(
        &self,
        _tree: &T,
        _q_node: NodeId,
        _r_node: NodeId,
        _dsu: &crate::dsu::DisjointSet,
        _node_comp: &[u32],
        _comp_best_dist: &mut [Distance],
        _comp_best_edge: &mut [[PointId; 2]],
    ) -> Option<u64> {
        None
    }
}

/// Default [`TreeMetric`] delegating directly to the underlying [`MetricTree`]'s native metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BaseTreeMetric;

impl<T: MetricTree> TreeMetric<T> for BaseTreeMetric {
    #[inline]
    fn raw_point_distance(&self, tree: &T, p: PointId, q: PointId) -> Distance {
        tree.raw_point_distance(p, tree, q)
    }

    #[inline]
    fn raw_point_distance_at_leaf_pos(
        &self,
        tree: &T,
        q_node: NodeId,
        q_offset: usize,
        p: PointId,
        r_node: NodeId,
        r_offset: usize,
        q: PointId,
    ) -> Distance {
        tree.raw_point_distance_at_leaf_pos(q_node, q_offset, p, tree, r_node, r_offset, q)
    }

    #[inline]
    fn raw_min_node_distance(&self, tree: &T, q_node: NodeId, r_node: NodeId) -> Distance {
        tree.raw_min_distance(q_node, tree, r_node)
    }

    #[inline]
    fn finalize_distance(&self, tree: &T, raw: Distance) -> Distance {
        tree.finalize_distance(raw)
    }

    #[inline]
    fn boruvka_leaf_fast_path(
        &self,
        tree: &T,
        q_node: NodeId,
        r_node: NodeId,
        dsu: &crate::dsu::DisjointSet,
        node_comp: &[u32],
        comp_best_dist: &mut [Distance],
        comp_best_edge: &mut [[PointId; 2]],
    ) -> Option<u64> {
        tree.boruvka_eval_leaf_pair(
            q_node,
            r_node,
            dsu,
            node_comp,
            comp_best_dist,
            comp_best_edge,
            None,
        )
    }
}

/// Computes a postorder traversal of all arena nodes in `tree` (independent of arena layout).
pub fn tree_postorder<T: MetricTree>(tree: &T) -> Vec<NodeId> {
    let root = tree.root();
    if root == crate::types::NULL_NODE {
        return Vec::new();
    }
    let mut stack = Vec::with_capacity(tree.num_nodes());
    let mut postorder = Vec::with_capacity(tree.num_nodes());
    let mut children = Vec::with_capacity(8);
    stack.push(root);
    while let Some(u) = stack.pop() {
        postorder.push(u);
        children.clear();
        tree.children(u, &mut children);
        for &c in &children {
            stack.push(c);
        }
    }
    postorder.reverse();
    postorder
}

/// Shared lazy binary-AABB auxiliary arrays computed in one bottom-up $O(d n)$ pass for
/// `KdTree` and `SplitTree`.
pub(crate) struct BinaryAabbAux {
    pub(crate) parent: Vec<NodeId>,
    pub(crate) depth: Vec<u32>,
    pub(crate) points_begin: Vec<u32>,
    pub(crate) aabb_mins: Vec<f64>,
    pub(crate) aabb_maxs: Vec<f64>,
    pub(crate) postorder: Vec<NodeId>,
    pub(crate) inv_order: Vec<PointId>,
}

/// Computes parent links, depths, `points_begin`, tight per-node AABBs, postorder, and
/// `inv_order` for a binary AABB tree arena in a single $O(d n)$ pass.
pub(crate) fn compute_binary_aabb_aux<'a, N>(
    nodes: &[N],
    dim: usize,
    order: &[PointId],
    is_leaf: impl Fn(&N) -> bool,
    children_or_range: impl Fn(&N) -> (u32, u32),
    point_at_pos: impl Fn(usize) -> &'a [f64],
) -> BinaryAabbAux {
    let n_nodes = nodes.len();
    let mut parent = vec![crate::types::NULL_NODE; n_nodes];
    let mut depth = vec![0u32; n_nodes];
    let mut postorder = Vec::with_capacity(n_nodes);
    let mut stack = Vec::with_capacity(n_nodes.min(128));
    stack.push(0u32);
    while let Some(u) = stack.pop() {
        postorder.push(u);
        let node = &nodes[u as usize];
        if !is_leaf(node) {
            let (l, r) = children_or_range(node);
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

    let mut points_begin = vec![0u32; n_nodes];
    let mut aabb_mins = vec![f64::INFINITY; n_nodes * dim];
    let mut aabb_maxs = vec![f64::NEG_INFINITY; n_nodes * dim];
    for &nid_u32 in &postorder {
        let nid = nid_u32 as usize;
        let node = &nodes[nid];
        let (a, b) = children_or_range(node);
        let off = nid * dim;
        if is_leaf(node) {
            points_begin[nid] = a;
            for pos in a as usize..b as usize {
                let pt = point_at_pos(pos);
                for j in 0..dim {
                    aabb_mins[off + j] = aabb_mins[off + j].min(pt[j]);
                    aabb_maxs[off + j] = aabb_maxs[off + j].max(pt[j]);
                }
            }
        } else {
            let (l, r) = (a as usize, b as usize);
            points_begin[nid] = points_begin[l];
            let (loff, roff) = (l * dim, r * dim);
            for j in 0..dim {
                aabb_mins[off + j] = aabb_mins[loff + j].min(aabb_mins[roff + j]);
                aabb_maxs[off + j] = aabb_maxs[loff + j].max(aabb_maxs[roff + j]);
            }
        }
    }

    BinaryAabbAux {
        parent,
        depth,
        points_begin,
        aabb_mins,
        aabb_maxs,
        postorder,
        inv_order: crate::types::inverse_permutation(order),
    }
}

/// Emits the shared [`MetricTree`] methods for binary AABB trees (`KdTree`, `SplitTree`).
macro_rules! aabb_binary_metric_tree_methods {
    ($aux_fn:ident, $furthest_field:ident, $point_by_id:ident) => {
        #[inline]
        fn root(&self) -> NodeId {
            if self.nodes.is_empty() { NULL_NODE } else { 0 }
        }

        #[inline]
        fn parent(&self, node: NodeId) -> NodeId {
            self.$aux_fn().parent[node as usize]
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
                let begin = self.$aux_fn().points_begin[node as usize] as usize;
                &self.order[begin..begin + n.count as usize]
            }
        }

        #[inline]
        fn num_descendants(&self, node: NodeId) -> usize {
            self.nodes[node as usize].count as usize
        }

        #[inline]
        fn furthest_descendant_dist(&self, node: NodeId) -> Distance {
            self.$aux_fn().$furthest_field[node as usize]
        }

        #[inline]
        fn point_distance(&self, self_pt: PointId, other: &Self, other_pt: PointId) -> Distance {
            self.metric
                .distance(self.$point_by_id(self_pt), other.$point_by_id(other_pt))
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
        fn raw_point_distance(
            &self,
            self_pt: PointId,
            other: &Self,
            other_pt: PointId,
        ) -> Distance {
            let a = self.$point_by_id(self_pt);
            let b = other.$point_by_id(other_pt);
            if matches!(self.metric.lp_kind(), Some(LpMetric::Euclidean)) {
                euclid_dist_sq_unrolled(a, b)
            } else {
                self.metric.raw_distance(a, b)
            }
        }

        #[inline]
        fn raw_min_distance(
            &self,
            self_node: NodeId,
            other: &Self,
            other_node: NodeId,
        ) -> Distance {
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
    };
}

pub(crate) use aabb_binary_metric_tree_methods;
