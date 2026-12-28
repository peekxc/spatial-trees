//! Well-Separated Pair Decomposition (WSPD) trait, builder, and downstream geometric solvers.
//!
//! Given a finite point set $S$ indexed by any [`WspdTree`] (such as a Callahan–Kosaraju
//! [`SplitTree`], [`GreedyTree`], or [`CoverTree`]) and a separation factor $s > 0$, a
//! WSPD partitions all unordered pairs of distinct-location points into $m = O(s^d n)$
//! well-separated node pairs $(u_i, v_i)$ satisfying
//! $d(c_{u_i}, c_{v_i}) \ge (s + 2)\max(\rho_{u_i}, \rho_{v_i})$.
//!
//! This module provides exact closest pair, exact $k$-closest pairs, geometric $t$-spanners,
//! exact and $(1 + \varepsilon)$-approximate all-nearest neighbors, $(1 - \varepsilon)$-approximate
//! diameter, and both $(1 + \varepsilon)$-approximate and exact (bichromatic closest pair) MSTs.

use std::collections::BinaryHeap;

use crate::covertree::CoverTree;
use crate::dsu::DisjointSet;
use crate::dual_tree::{MstResult, TraversalStats};
use crate::greedy_tree::GreedyTree;
use crate::metrics::Metric;
use crate::split_tree::SplitTree;
use crate::tree::MetricTree;
use crate::types::{
    Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, err_msg, impl_total_ord,
};

/// Spatial or metric tree supporting Well-Separated Pair Decompositions.
///
/// Extends [`MetricTree`] with node enclosing-ball geometry (`enclosing_radius`,
/// `center_distance`, `separation_distance`) and a monotone split measure (`split_measure`)
/// controlling which node of an unseparated pair is expanded during `find_pairs`.
pub trait WspdTree: MetricTree {
    /// Returns the enclosing ball radius $\rho_u$ of `node` around its geometric center.
    fn enclosing_radius(&self, node: NodeId) -> Distance;

    /// Returns a sound upper bound on $\max_{p \in S_u} d(p, \mathrm{rep}(u))$ for `node`.
    #[inline]
    fn representative_radius(&self, node: NodeId) -> Distance {
        self.enclosing_radius(node)
    }

    /// Returns `true` when `representative(u)` is the exact center of `enclosing_radius(u)`
    /// (allowing the tighter $s = 2(t + 1) / (t - 1)$ spanner separation bound).
    #[inline]
    fn representative_is_center(&self) -> bool {
        true
    }

    /// Returns the distance between the enclosing-ball centers of nodes `u` and `v`.
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance;

    /// Returns a sound lower bound on $\min_{p \in S_u, q \in S_v} d(p, q)$.
    #[inline]
    fn separation_distance(&self, u: NodeId, v: NodeId) -> Distance {
        (self.center_distance(u, v) - self.enclosing_radius(u) - self.enclosing_radius(v)).max(0.0)
    }

    /// Returns the non-negative split priority measure of `node` (e.g., $L_{\max}(R(u))$ for
    /// [`SplitTree`] or ball radius $\rho_u$ for metric trees).
    fn split_measure(&self, node: NodeId) -> Distance;

    /// Returns a canonical representative point ID belonging to `node`.
    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.point_slice(node)[0]
    }

    /// Returns `(rep(u), rep(v), d(rep(u), rep(v)))` for a node pair `(u, v)`.
    #[inline]
    fn representative_distance(&self, u: NodeId, v: NodeId) -> (PointId, PointId, Distance) {
        let pu = self.representative(u);
        let pv = self.representative(v);
        (pu, pv, self.point_distance(pu, self, pv))
    }

    /// Returns `true` when nodes `u` and `v` are $s$-well-separated:
    /// $d_{\mathrm{sep}}(u, v) \ge s \cdot \max(\rho_u, \rho_v)$.
    #[inline]
    fn is_well_separated(&self, u: NodeId, v: NodeId, s: f64) -> bool {
        let r = self.enclosing_radius(u).max(self.enclosing_radius(v));
        self.separation_distance(u, v) >= s * r
    }
}

impl<M: Metric> WspdTree for SplitTree<M> {
    #[inline]
    fn enclosing_radius(&self, node: NodeId) -> Distance {
        SplitTree::enclosing_radius(self, node)
    }

    #[inline]
    fn representative_radius(&self, node: NodeId) -> Distance {
        self.rep_radius(node)
    }

    #[inline]
    fn representative_is_center(&self) -> bool {
        false
    }

    #[inline]
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        SplitTree::center_distance(self, u, v)
    }

    #[inline]
    fn separation_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let ball_sep = (SplitTree::center_distance(self, u, v)
            - SplitTree::enclosing_radius(self, u)
            - SplitTree::enclosing_radius(self, v))
        .max(0.0);
        self.min_distance(u, self, v).max(ball_sep)
    }

    #[inline]
    fn split_measure(&self, node: NodeId) -> Distance {
        self.max_side(node)
    }

    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.representative_point(node)
    }

    #[inline]
    fn representative_distance(&self, u: NodeId, v: NodeId) -> (PointId, PointId, Distance) {
        self.representative_pair_distance(u, v)
    }
}

impl WspdTree for GreedyTree {
    #[inline]
    fn enclosing_radius(&self, node: NodeId) -> Distance {
        self.nodes()[node as usize].radius
    }

    #[inline]
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let cu = self.nodes()[u as usize].center;
        let cv = self.nodes()[v as usize].center;
        self.point_distance(cu, self, cv)
    }

    #[inline]
    fn split_measure(&self, node: NodeId) -> Distance {
        self.nodes()[node as usize].radius
    }

    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.nodes()[node as usize].center
    }
}

impl WspdTree for CoverTree {
    #[inline]
    fn enclosing_radius(&self, node: NodeId) -> Distance {
        self.furthest_descendant_dist(node)
    }

    #[inline]
    fn center_distance(&self, u: NodeId, v: NodeId) -> Distance {
        let cu = self.node_center(u);
        let cv = self.node_center(v);
        self.point_distance(cu, self, cv)
    }

    #[inline]
    fn split_measure(&self, node: NodeId) -> Distance {
        self.furthest_descendant_dist(node)
    }

    #[inline]
    fn representative(&self, node: NodeId) -> PointId {
        self.node_center(node)
    }
}

/// Strategy used by [`Wspd::mst`] to extract a spanning tree from a WSPD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MstMethod {
    /// Kruskal on representative edges: certified $(1 + 4/s)$-approximate MST for $s > 2$.
    #[default]
    Approx,
    /// Kruskal on exact bichromatic closest pairs per WSPD pair: exact MST for $s > 2$.
    Bcp,
}

impl MstMethod {
    /// Parses a canonical WSPD MST method name (`"approx"` or `"bcp"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "approx" => Ok(Self::Approx),
            "bcp" | "exact" => Ok(Self::Bcp),
            other => Err(TreeError::InvalidParameter(format!(
                "method must be 'approx' or 'bcp', got '{other}'"
            ))),
        }
    }
}

/// Strategy used to construct a geometric $t$-spanner from a [`WspdTree`] or [`Wspd`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpannerMethod {
    /// Linear-space WSPD-backed exact greedy $t$-spanner (Alewijnse–Bouts–ten Brink–Buchin 2013/2015;
    /// Bouts–ten Brink–Buchin 2014) using node-pair pruning and admissible metric A\* checks.
    #[default]
    Greedy,
    /// Two-stage WSPD-pruned $t$-spanner: extracts a $\sqrt{t}$-spanner WSPD and prunes its
    /// representative edges with bounded A\* at threshold $\sqrt{t}$, certifying stretch $\le t$.
    Pruned,
    /// Direct Callahan–Kosaraju WSPD representative spanner (one edge per well-separated pair).
    Wspd,
}

impl SpannerMethod {
    /// Parses a canonical spanner construction method (`"greedy"`, `"pruned"`, or `"wspd"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "greedy" => Ok(Self::Greedy),
            "pruned" => Ok(Self::Pruned),
            "wspd" => Ok(Self::Wspd),
            other => Err(TreeError::InvalidParameter(format!(
                "method must be 'greedy', 'pruned', or 'wspd', got '{other}'"
            ))),
        }
    }
}

/// Geometric $t$-spanner graph extracted from a WSPD.
#[derive(Debug, Clone, PartialEq)]
pub struct SpannerResult {
    /// Deduplicated undirected edges `[u, v]` (`u < v`) sorted by ascending `(weight, u, v)`.
    pub edges: Vec<[PointId; 2]>,
    /// Edge lengths matching `edges` one-to-one.
    pub weights: Vec<Distance>,
    /// Certified worst-case stretch bound ($\le t$).
    pub stretch: f64,
}

/// Approximate diameter and farthest-pair estimate extracted from a WSPD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiameterResult {
    /// Representative farthest pair `[u, v]` (`u <= v`).
    pub pair: [PointId; 2],
    /// Exact metric distance $d(u, v)$ (a valid lower bound on true diameter $D$).
    pub distance: Distance,
    /// Certified upper bound $\max_{(A, B) \in \mathcal{W}} d_{\max}(A, B) \ge D$.
    pub upper_bound: Distance,
    /// Certified approximation ratio $1 - 4/s$ when $s > 4$, else `0.0`.
    pub approx_ratio: f64,
}

/// Well-Separated Pair Decomposition (WSPD) stored as flat node-pair indices over a [`WspdTree`].
#[derive(Debug, Clone, PartialEq)]
pub struct Wspd {
    s: f64,
    n_points: usize,
    pairs: Vec<[NodeId; 2]>,
    duplicate_leaves: Vec<NodeId>,
}

impl Wspd {
    /// Constructs an $s$-WSPD over `tree` using Callahan–Kosaraju's iterative `find_pairs`.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `s` is not finite or `s <= 0.0`.
    pub fn build<T: WspdTree>(tree: &T, s: f64) -> Result<Self, TreeError> {
        if !s.is_finite() || s <= 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "separation factor s must be finite and > 0",
                "separation factor s must be finite and > 0, got {s}"
            )));
        }
        let n_points = tree.num_points();
        let n_nodes = tree.num_nodes();
        if n_points <= 1 || n_nodes == 0 {
            return Ok(Self {
                s,
                n_points,
                pairs: Vec::new(),
                duplicate_leaves: Vec::new(),
            });
        }

        let mut pairs = Vec::with_capacity(n_points.saturating_mul(4));
        let mut duplicate_leaves = Vec::new();
        let mut stack: Vec<(NodeId, NodeId)> = Vec::with_capacity(128);
        let mut children_u: Vec<NodeId> = Vec::with_capacity(8);
        let mut children_v: Vec<NodeId> = Vec::with_capacity(8);

        // Seed `find_pairs` with all unordered child pairs of every internal node.
        for nid in 0..n_nodes as NodeId {
            if tree.is_leaf(nid) {
                if tree.num_descendants(nid) >= 2 {
                    duplicate_leaves.push(nid);
                }
                continue;
            }
            children_u.clear();
            tree.children(nid, &mut children_u);
            for i in 0..children_u.len() {
                for j in (i + 1)..children_u.len() {
                    stack.push((children_u[i], children_u[j]));
                }
            }
        }

        while let Some((u, v)) = stack.pop() {
            let u_leaf = tree.is_leaf(u);
            let v_leaf = tree.is_leaf(v);
            if (u_leaf && v_leaf) || tree.is_well_separated(u, v, s) {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                pairs.push([lo, hi]);
                continue;
            }
            if expand_first(tree, u, v, u_leaf, v_leaf) {
                children_u.clear();
                tree.children(u, &mut children_u);
                for &c in children_u.iter().rev() {
                    stack.push((c, v));
                }
            } else {
                children_v.clear();
                tree.children(v, &mut children_v);
                for &c in children_v.iter().rev() {
                    stack.push((u, c));
                }
            }
        }

        Ok(Self {
            s,
            n_points,
            pairs,
            duplicate_leaves,
        })
    }

    /// Returns the separation factor $s > 0$.
    #[inline]
    #[must_use]
    pub fn separation(&self) -> f64 {
        self.s
    }

    /// Returns the number of indexed points.
    #[inline]
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.n_points
    }

    /// Returns the number of well-separated node pairs $m = |\mathcal{W}|$.
    #[inline]
    #[must_use]
    pub fn num_pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Returns the slice of canonical node pairs `[u, v]` (`u < v`).
    #[inline]
    #[must_use]
    pub fn pairs(&self) -> &[[NodeId; 2]] {
        &self.pairs
    }

    /// Returns leaf node IDs containing two or more coincident (zero-distance) points.
    #[inline]
    #[must_use]
    pub fn duplicate_leaves(&self) -> &[NodeId] {
        &self.duplicate_leaves
    }

    /// Materializes representative edges `[rep(u), rep(v)]` and their distances for every pair.
    #[must_use]
    pub fn representative_edges<T: WspdTree>(
        &self,
        tree: &T,
    ) -> (Vec<[PointId; 2]>, Vec<Distance>) {
        let mut edges = Vec::with_capacity(self.pairs.len());
        let mut weights = Vec::with_capacity(self.pairs.len());
        for &[u, v] in &self.pairs {
            let (pu, pv, d) = tree.representative_distance(u, v);
            let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
            edges.push([lo, hi]);
            weights.push(d);
        }
        (edges, weights)
    }

    /// Verifies separation bounds and (for $n \le 256$) exact partition of all $\binom{n}{2}$ pairs.
    pub fn verify_invariants<T: WspdTree>(&self, tree: &T) -> Result<(), TreeError> {
        let tol = 1e-10;
        for &(pair_idx, &[u, v]) in &self.pairs.iter().enumerate().collect::<Vec<_>>() {
            if u == v {
                return Err(TreeError::InvariantViolation(format!(
                    "WSPD pair {pair_idx} contains identical nodes {u}"
                )));
            }
            let r = tree.enclosing_radius(u).max(tree.enclosing_radius(v));
            let d_sep = tree.separation_distance(u, v);
            if d_sep + tol * (1.0 + d_sep) < self.s * r {
                return Err(TreeError::InvariantViolation(format!(
                    "WSPD pair {pair_idx} ({u}, {v}) violates separation: d_sep={d_sep} < {}*{r}",
                    self.s
                )));
            }
        }
        if self.n_points <= 256 && self.n_points >= 2 {
            let n = self.n_points;
            let mut covered = vec![0u32; n * n];
            for &leaf in &self.duplicate_leaves {
                let pts = tree.point_slice(leaf);
                for i in 0..pts.len() {
                    for j in (i + 1)..pts.len() {
                        let [lo, hi] = ordered_pair(pts[i], pts[j]);
                        covered[lo as usize * n + hi as usize] += 1;
                    }
                }
            }
            for &[u, v] in &self.pairs {
                for &p in tree.point_slice(u) {
                    for &q in tree.point_slice(v) {
                        let [lo, hi] = ordered_pair(p, q);
                        covered[lo as usize * n + hi as usize] += 1;
                    }
                }
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let count = covered[i * n + j];
                    if count != 1 {
                        return Err(TreeError::InvariantViolation(format!(
                            "unordered pair ({i}, {j}) covered {count} times instead of 1"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes the exact closest pair of distinct points (requires $s > 2$).
    pub fn closest_pair<T: WspdTree>(
        &self,
        tree: &T,
    ) -> Result<Option<([PointId; 2], Distance)>, TreeError> {
        if self.n_points < 2 {
            return Ok(None);
        }
        if self.s <= 2.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "closest_pair requires separation s > 2",
                "closest_pair requires separation s > 2, got {}",
                self.s
            )));
        }
        // Any zero-radius duplicate leaf immediately gives an exact zero-distance closest pair.
        let mut best: Option<([PointId; 2], Distance)> = None;
        for &leaf in &self.duplicate_leaves {
            let pts = tree.point_slice(leaf);
            if pts.len() >= 2 {
                let cand = (two_smallest(pts), 0.0);
                best = Some(match best {
                    None => cand,
                    Some(prev) if cand.0 < prev.0 => cand,
                    Some(prev) => prev,
                });
            }
        }
        if best.is_some() {
            return Ok(best);
        }

        // For s > 2, the closest pair is guaranteed to be a singleton-singleton WSPD pair.
        for &[u, v] in &self.pairs {
            if tree.num_descendants(u) == 1 && tree.num_descendants(v) == 1 {
                let pu = tree.point_slice(u)[0];
                let pv = tree.point_slice(v)[0];
                let d = tree.point_distance(pu, tree, pv);
                let pair = ordered_pair(pu, pv);
                let better = match best {
                    None => true,
                    Some((bp, bd)) => d < bd || (d.to_bits() == bd.to_bits() && pair < bp),
                };
                if better {
                    best = Some((pair, d));
                }
            }
        }
        Ok(best)
    }

    /// Computes the exact $k$ closest unordered pairs of points using best-first WSPD refinement.
    #[must_use]
    pub fn k_closest_pairs<T: WspdTree>(
        &self,
        tree: &T,
        k: usize,
    ) -> Vec<([PointId; 2], Distance)> {
        if k == 0 || self.n_points < 2 {
            return Vec::new();
        }
        let max_pairs = self.n_points.saturating_mul(self.n_points - 1) / 2;
        let target = k.min(max_pairs);
        let mut out: Vec<([PointId; 2], Distance)> = Vec::with_capacity(target);

        // Emit zero-distance intra-leaf pairs first (sorted deterministically).
        if !self.duplicate_leaves.is_empty() {
            let mut dup_pairs = Vec::new();
            for &leaf in &self.duplicate_leaves {
                let mut pts = tree.point_slice(leaf).to_vec();
                pts.sort_unstable();
                for i in 0..pts.len() {
                    for j in (i + 1)..pts.len() {
                        dup_pairs.push([pts[i], pts[j]]);
                    }
                }
            }
            dup_pairs.sort_unstable();
            for pair in dup_pairs.into_iter().take(target) {
                out.push((pair, 0.0));
            }
            if out.len() == target {
                return out;
            }
        }

        // Min-heap over both unexpanded node pairs (u, v) and resolved point pairs (p, q).
        let mut heap: BinaryHeap<PairHeapItem> = BinaryHeap::with_capacity(self.pairs.len());
        for &[u, v] in &self.pairs {
            let lb = tree.min_distance(u, tree, v);
            heap.push(PairHeapItem::node_pair(lb, u, v));
        }

        let mut children_buf: Vec<NodeId> = Vec::with_capacity(8);
        while out.len() < target {
            let Some(item) = heap.pop() else {
                break;
            };
            if item.is_point_pair {
                out.push(([item.a, item.b], item.dist));
                continue;
            }
            let (u, v) = (item.a, item.b);
            let u_leaf = tree.is_leaf(u);
            let v_leaf = tree.is_leaf(v);
            if u_leaf && v_leaf {
                for &p in tree.point_slice(u) {
                    for &q in tree.point_slice(v) {
                        let d = tree.point_distance(p, tree, q);
                        let [lo, hi] = ordered_pair(p, q);
                        heap.push(PairHeapItem::point_pair(d, lo, hi));
                    }
                }
                continue;
            }
            children_buf.clear();
            if expand_first(tree, u, v, u_leaf, v_leaf) {
                tree.children(u, &mut children_buf);
                for &c in &children_buf {
                    let lb = tree.min_distance(c, tree, v);
                    heap.push(PairHeapItem::node_pair(lb, c, v));
                }
            } else {
                tree.children(v, &mut children_buf);
                for &c in &children_buf {
                    let lb = tree.min_distance(u, tree, c);
                    heap.push(PairHeapItem::node_pair(lb, u, c));
                }
            }
        }
        out
    }

    /// Returns the certified raw WSPD spanner stretch for separation `s` on `tree`.
    #[inline]
    #[must_use]
    pub fn certified_wspd_stretch<T: WspdTree>(tree: &T, s: f64) -> f64 {
        let c = if tree.representative_is_center() {
            2.0
        } else {
            4.0
        };
        if s > c {
            (s + c) / (s - c)
        } else {
            f64::INFINITY
        }
    }

    /// Returns the minimum WSPD separation $s$ certifying raw representative stretch $\le t$.
    ///
    /// Uses $s = 2(t + 1)/(t - 1)$ when node representatives are ball centers (`GreedyTree`,
    /// `CoverTree`) and $s = 4(t + 1)/(t - 1)$ for general box-centered representatives
    /// (`SplitTree`).
    #[inline]
    #[must_use]
    pub fn required_spanner_separation<T: WspdTree>(tree: &T, t: f64) -> f64 {
        let c = if tree.representative_is_center() {
            2.0
        } else {
            4.0
        };
        c * (t + 1.0) / (t - 1.0)
    }

    /// Extracts the direct representative geometric $t$-spanner graph of this WSPD.
    ///
    /// Certified stretch is $(s + 2) / (s - 2)$ for center-representative trees ($s > 2$)
    /// and $(s + 4) / (s - 4)$ for general trees ($s > 4$).
    #[must_use]
    pub fn spanner<T: WspdTree>(&self, tree: &T) -> SpannerResult {
        let stretch = Self::certified_wspd_stretch(tree, self.s);
        if self.n_points <= 1 {
            return SpannerResult {
                edges: Vec::new(),
                weights: Vec::new(),
                stretch,
            };
        }
        let mut raw: Vec<(Distance, PointId, PointId)> =
            Vec::with_capacity(self.pairs.len() + self.n_points);
        push_duplicate_star_edges(tree, &self.duplicate_leaves, &mut raw);
        for &[u, v] in &self.pairs {
            let (pu, pv, d) = tree.representative_distance(u, v);
            let [lo, hi] = ordered_pair(pu, pv);
            raw.push((d, lo, hi));
        }
        finalize_spanner_edges(raw, stretch)
    }

    /// Computes a certified geometric $t$-spanner directly over `tree` using `method`.
    ///
    /// - [`SpannerMethod::Greedy`]: linear-space WSPD-backed exact greedy $t$-spanner
    ///   (Alewijnse–Bouts–ten Brink–Buchin 2013/2015; Bouts–ten Brink–Buchin 2014).
    /// - [`SpannerMethod::Pruned`]: two-stage WSPD ($\sqrt{t}$) + bounded A\* greedy pruning ($\sqrt{t}$).
    /// - [`SpannerMethod::Wspd`]: direct Callahan–Kosaraju representative WSPD edges.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `t` is not finite or `t <= 1.0`.
    pub fn build_spanner<T: WspdTree>(
        tree: &T,
        t: f64,
        method: SpannerMethod,
    ) -> Result<SpannerResult, TreeError> {
        validate_stretch(t)?;
        match method {
            SpannerMethod::Greedy => Self::greedy_spanner(tree, t),
            SpannerMethod::Pruned => Self::pruned_spanner(tree, t),
            SpannerMethod::Wspd => {
                let s = Self::required_spanner_separation(tree, t);
                let w = Self::build(tree, s)?;
                Ok(w.spanner(tree))
            }
        }
    }

    /// Computes a geometric $t$-spanner from this prebuilt WSPD using `method`.
    ///
    /// - [`SpannerMethod::Greedy`]: exact greedy $t$-spanner seeded from `self.pairs` (valid for any $s > 0$).
    /// - [`SpannerMethod::Pruned`]: prunes `self`'s representative edges at threshold $t_2 = t / t_1$
    ///   when `self` certifies $t_1 < t$ (else returns an error).
    /// - [`SpannerMethod::Wspd`]: returns `self.spanner(tree)` directly when certified stretch $\le t$.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `t <= 1.0` or `self.s` is too small for `method`.
    pub fn spanner_with_method<T: WspdTree>(
        &self,
        tree: &T,
        t: f64,
        method: SpannerMethod,
    ) -> Result<SpannerResult, TreeError> {
        validate_stretch(t)?;
        match method {
            SpannerMethod::Greedy => Ok(greedy_spanner_from_seeds(
                tree,
                t,
                &self.duplicate_leaves,
                &self.pairs,
            )),
            SpannerMethod::Pruned => {
                let t1 = Self::certified_wspd_stretch(tree, self.s);
                if !t1.is_finite() || t1 >= t {
                    return Err(TreeError::InvalidParameter(err_msg!(
                        "prebuilt WSPD stretch must be strictly less than target t for pruned spanner",
                        "prebuilt WSPD stretch {t1:.4} must be strictly less than target t={t} for pruned spanner"
                    )));
                }
                let t2 = t / t1;
                let base = self.spanner(tree);
                Ok(prune_candidate_edges(
                    tree,
                    &base.edges,
                    &base.weights,
                    t2,
                    t,
                ))
            }
            SpannerMethod::Wspd => {
                let cert = Self::certified_wspd_stretch(tree, self.s);
                if cert > t + 1e-12 {
                    return Err(TreeError::InvalidParameter(err_msg!(
                        "prebuilt WSPD separation is too small for target stretch t",
                        "prebuilt WSPD s={} certifies stretch {cert:.4} > target t={t}",
                        self.s
                    )));
                }
                Ok(self.spanner(tree))
            }
        }
    }

    /// Linear-space exact greedy $t$-spanner using WSPD subtree-pair pruning and metric A\*.
    ///
    /// Implements the WSPD-backed linear-space framework of Alewijnse, Bouts, ten Brink, and
    /// Buchin (*ESA* 2013 / *Algorithmica* 2015) and Bouts, ten Brink, and Buchin (*ALENEX* 2014):
    /// internal node child pairs partition $\binom{n}{2}$ in $O(n)$ space, pairs are popped in
    /// ascending lower-bound distance order, and any well-separated node pair $(u, v)$ whose
    /// representatives already satisfy $\delta_G(\mathrm{rep}_u, \mathrm{rep}_v) \le t \cdot (d_{\min}(u, v) - r_u - r_v)$
    /// is pruned in its entirety without ever enumerating its point pairs.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `t` is not finite or `t <= 1.0`.
    pub fn greedy_spanner<T: WspdTree>(tree: &T, t: f64) -> Result<SpannerResult, TreeError> {
        validate_stretch(t)?;
        let n_points = tree.num_points();
        let n_nodes = tree.num_nodes();
        if n_points <= 1 || n_nodes == 0 {
            return Ok(SpannerResult {
                edges: Vec::new(),
                weights: Vec::new(),
                stretch: t,
            });
        }
        let mut duplicate_leaves = Vec::new();
        let mut seeds = Vec::with_capacity(n_nodes);
        let mut child_buf = Vec::with_capacity(8);
        for nid in 0..n_nodes as NodeId {
            if tree.is_leaf(nid) {
                if tree.num_descendants(nid) >= 2 {
                    duplicate_leaves.push(nid);
                }
                continue;
            }
            child_buf.clear();
            tree.children(nid, &mut child_buf);
            for i in 0..child_buf.len() {
                for j in (i + 1)..child_buf.len() {
                    seeds.push([child_buf[i], child_buf[j]]);
                }
            }
        }
        Ok(greedy_spanner_from_seeds(
            tree,
            t,
            &duplicate_leaves,
            &seeds,
        ))
    }

    /// Two-stage WSPD-pruned $t$-spanner: builds a $\sqrt{t}$-WSPD and prunes with bounded A\*.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `t` is not finite or `t <= 1.0`.
    pub fn pruned_spanner<T: WspdTree>(tree: &T, t: f64) -> Result<SpannerResult, TreeError> {
        validate_stretch(t)?;
        let n_points = tree.num_points();
        if n_points <= 1 || tree.num_nodes() == 0 {
            return Ok(SpannerResult {
                edges: Vec::new(),
                weights: Vec::new(),
                stretch: t,
            });
        }
        let t1 = t.sqrt();
        let t2 = t / t1;
        let s1 = Self::required_spanner_separation(tree, t1);
        let w = Self::build(tree, s1)?;
        let base = w.spanner(tree);
        Ok(prune_candidate_edges(
            tree,
            &base.edges,
            &base.weights,
            t2,
            t,
        ))
    }

    /// Computes a $(1 - 4/s)$-approximate diameter and certified upper bound in $O(|\mathcal{W}|)$ time.
    #[must_use]
    pub fn diameter<T: WspdTree>(&self, tree: &T) -> DiameterResult {
        let approx_ratio = if self.s > 4.0 {
            1.0 - 4.0 / self.s
        } else {
            0.0
        };
        if self.n_points == 0 {
            return DiameterResult {
                pair: [0, 0],
                distance: 0.0,
                upper_bound: 0.0,
                approx_ratio,
            };
        }
        if self.n_points == 1 || self.pairs.is_empty() {
            let p0 = if self.n_points >= 2 { 1 } else { 0 };
            return DiameterResult {
                pair: [0, p0],
                distance: 0.0,
                upper_bound: 0.0,
                approx_ratio,
            };
        }

        let mut best_pair = [0u32, 0u32];
        let mut best_dist = -1.0_f64;
        let mut upper_bound = 0.0_f64;
        for &[u, v] in &self.pairs {
            let (pu, pv, d) = tree.representative_distance(u, v);
            let pair = ordered_pair(pu, pv);
            if d > best_dist || (d.to_bits() == best_dist.to_bits() && pair < best_pair) {
                best_dist = d;
                best_pair = pair;
            }
            let ub = tree.max_distance(u, tree, v);
            if ub > upper_bound {
                upper_bound = ub;
            }
        }
        DiameterResult {
            pair: best_pair,
            distance: best_dist.max(0.0),
            upper_bound: upper_bound.max(best_dist.max(0.0)),
            approx_ratio,
        }
    }

    /// Computes exact (`approx = false`) or $(1 + 2/s)$-approximate (`approx = true`)
    /// all-nearest neighbors (1-NN excluding self) using this WSPD (requires $s > 2$).
    pub fn all_nearest_neighbors<T: WspdTree>(
        &self,
        tree: &T,
        approx: bool,
    ) -> Result<KnnResult, TreeError> {
        let n = self.n_points;
        if n <= 1 {
            return Ok(KnnResult {
                num_queries: n,
                k: 0,
                indices: Vec::new(),
                distances: Vec::new(),
            });
        }
        if self.s <= 2.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "all_nearest_neighbors requires separation s > 2",
                "all_nearest_neighbors requires separation s > 2, got {}",
                self.s
            )));
        }

        let mut best_dist = vec![f64::INFINITY; n];
        let mut best_id = vec![PointId::MAX; n];
        let mut leaf_of_point = vec![NULL_NODE; n];
        let mut candidates: Vec<Vec<NodeId>> = if approx {
            Vec::new()
        } else {
            vec![Vec::new(); n]
        };

        // Handle coincident points inside duplicate leaves directly (exact distance 0.0).
        for &leaf in &self.duplicate_leaves {
            let pts = tree.point_slice(leaf);
            if pts.len() >= 2 {
                let [min1, min2] = two_smallest(pts);
                for &p in pts {
                    best_dist[p as usize] = 0.0;
                    best_id[p as usize] = if p == min1 { min2 } else { min1 };
                    leaf_of_point[p as usize] = leaf;
                }
            }
        }

        // Single linear pass over WSPD pairs: for s > 2, every point's exact 1-NN belongs to
        // some pair ({p}, v) where the side containing p is a singleton.
        for &[u, v] in &self.pairs {
            let u_single = tree.num_descendants(u) == 1;
            let v_single = tree.num_descendants(v) == 1;
            if !u_single && !v_single {
                continue;
            }
            let (rep_u, rep_v, d) = tree.representative_distance(u, v);
            if u_single {
                let pu = rep_u as usize;
                leaf_of_point[pu] = u;
                if d < best_dist[pu]
                    || (d.to_bits() == best_dist[pu].to_bits() && rep_v < best_id[pu])
                {
                    best_dist[pu] = d;
                    best_id[pu] = rep_v;
                }
                if !approx && (!tree.is_leaf(v) || !v_single) {
                    candidates[pu].push(v);
                }
            }
            if v_single {
                let pv = rep_v as usize;
                leaf_of_point[pv] = v;
                if d < best_dist[pv]
                    || (d.to_bits() == best_dist[pv].to_bits() && rep_u < best_id[pv])
                {
                    best_dist[pv] = d;
                    best_id[pv] = rep_u;
                }
                if !approx && (!tree.is_leaf(u) || !u_single) {
                    candidates[pv].push(u);
                }
            }
        }

        if !approx {
            let mut stack: Vec<NodeId> = Vec::with_capacity(64);
            let mut child_buf: Vec<NodeId> = Vec::with_capacity(8);
            for p in 0..n {
                if best_dist[p] == 0.0 || candidates[p].is_empty() {
                    continue;
                }
                let p_leaf = leaf_of_point[p];
                let pid = p as PointId;
                stack.clear();
                for &cand in &candidates[p] {
                    if tree.min_distance(p_leaf, tree, cand) <= best_dist[p] {
                        stack.push(cand);
                    }
                }
                while let Some(node) = stack.pop() {
                    if tree.min_distance(p_leaf, tree, node) > best_dist[p] {
                        continue;
                    }
                    if tree.is_leaf(node) {
                        for &q in tree.point_slice(node) {
                            if q == pid {
                                continue;
                            }
                            let d = tree.point_distance(pid, tree, q);
                            if d < best_dist[p]
                                || (d.to_bits() == best_dist[p].to_bits() && q < best_id[p])
                            {
                                best_dist[p] = d;
                                best_id[p] = q;
                            }
                        }
                    } else {
                        child_buf.clear();
                        tree.children(node, &mut child_buf);
                        for &c in &child_buf {
                            if tree.min_distance(p_leaf, tree, c) <= best_dist[p] {
                                stack.push(c);
                            }
                        }
                    }
                }
            }
        }

        Ok(KnnResult {
            num_queries: n,
            k: 1,
            indices: best_id,
            distances: best_dist,
        })
    }

    /// Extracts an approximate (`MstMethod::Approx`, certified $(1 + 4/s)$-approximate) or
    /// exact (`MstMethod::Bcp`, bichromatic closest pair per pair) minimum spanning tree
    /// from this WSPD (requires $s > 2$).
    pub fn mst<T: WspdTree>(&self, tree: &T, method: MstMethod) -> Result<MstResult, TreeError> {
        if self.n_points <= 1 {
            return Ok(MstResult::empty());
        }
        if self.s <= 2.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "WSPD mst requires separation s > 2",
                "WSPD mst requires separation s > 2, got {}",
                self.s
            )));
        }

        let mut cand_edges: Vec<(Distance, PointId, PointId)> =
            Vec::with_capacity(self.pairs.len() + self.n_points);
        let mut stats = TraversalStats::one_round();
        push_duplicate_star_edges(tree, &self.duplicate_leaves, &mut cand_edges);

        match method {
            MstMethod::Approx => {
                for &[u, v] in &self.pairs {
                    let (pu, pv, d) = tree.representative_distance(u, v);
                    stats.base_cases += 1;
                    let [lo, hi] = ordered_pair(pu, pv);
                    cand_edges.push((d, lo, hi));
                }
            }
            MstMethod::Bcp => {
                let mut heap: BinaryHeap<PairHeapItem> = BinaryHeap::with_capacity(64);
                let mut child_buf: Vec<NodeId> = Vec::with_capacity(8);
                for &[u, v] in &self.pairs {
                    let (d, pair) =
                        bichromatic_closest_pair(tree, u, v, &mut heap, &mut child_buf, &mut stats);
                    cand_edges.push((d, pair[0], pair[1]));
                }
            }
        }

        cand_edges.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut dsu = DisjointSet::new(self.n_points);
        let mut edges = Vec::with_capacity(self.n_points - 1);
        let mut weights = Vec::with_capacity(self.n_points - 1);
        for (w, u, v) in cand_edges {
            if dsu.union(u, v) {
                edges.push([u, v]);
                weights.push(w);
                if edges.len() == self.n_points - 1 {
                    break;
                }
            }
        }

        Ok(MstResult {
            edges,
            weights,
            stats,
        })
    }
}

/// Computes the exact bichromatic closest pair between subtrees `u` and `v` via best-first search.
fn bichromatic_closest_pair<T: WspdTree>(
    tree: &T,
    u: NodeId,
    v: NodeId,
    heap: &mut BinaryHeap<PairHeapItem>,
    child_buf: &mut Vec<NodeId>,
    stats: &mut TraversalStats,
) -> (Distance, [PointId; 2]) {
    let rep_u = tree.representative(u);
    let rep_v = tree.representative(v);
    let mut best_dist = tree.point_distance(rep_u, tree, rep_v);
    let mut best_pair = ordered_pair(rep_u, rep_v);
    stats.base_cases += 1;

    if tree.num_descendants(u) == 1 && tree.num_descendants(v) == 1 {
        return (best_dist, best_pair);
    }

    heap.clear();
    let root_lb = tree.min_distance(u, tree, v);
    stats.node_scores += 1;
    if root_lb > best_dist {
        stats.prunes += 1;
        return (best_dist, best_pair);
    }
    heap.push(PairHeapItem::node_pair(root_lb, u, v));

    while let Some(item) = heap.pop() {
        if item.dist > best_dist {
            stats.prunes += 1 + heap.len() as u64;
            break;
        }
        let (a, b) = (item.a, item.b);
        let a_leaf = tree.is_leaf(a);
        let b_leaf = tree.is_leaf(b);
        if a_leaf && b_leaf {
            for &p in tree.point_slice(a) {
                for &q in tree.point_slice(b) {
                    let d = tree.point_distance(p, tree, q);
                    stats.base_cases += 1;
                    let pair = ordered_pair(p, q);
                    if d < best_dist || (d.to_bits() == best_dist.to_bits() && pair < best_pair) {
                        best_dist = d;
                        best_pair = pair;
                    }
                }
            }
            continue;
        }
        child_buf.clear();
        if expand_first(tree, a, b, a_leaf, b_leaf) {
            tree.children(a, child_buf);
            for &c in child_buf.iter() {
                let lb = tree.min_distance(c, tree, b);
                stats.node_scores += 1;
                if lb <= best_dist {
                    heap.push(PairHeapItem::node_pair(lb, c, b));
                } else {
                    stats.prunes += 1;
                }
            }
        } else {
            tree.children(b, child_buf);
            for &c in child_buf.iter() {
                let lb = tree.min_distance(a, tree, c);
                stats.node_scores += 1;
                if lb <= best_dist {
                    heap.push(PairHeapItem::node_pair(lb, a, c));
                } else {
                    stats.prunes += 1;
                }
            }
        }
    }

    (best_dist, best_pair)
}

#[inline]
fn expand_first<T: WspdTree>(tree: &T, u: NodeId, v: NodeId, u_leaf: bool, v_leaf: bool) -> bool {
    if u_leaf {
        false
    } else if v_leaf {
        true
    } else {
        let mu = tree.split_measure(u);
        let mv = tree.split_measure(v);
        mu > mv || (mu == mv && tree.num_descendants(u) >= tree.num_descendants(v))
    }
}

#[inline]
fn two_smallest(pts: &[PointId]) -> [PointId; 2] {
    let (mut a, mut b) = (PointId::MAX, PointId::MAX);
    for &id in pts {
        if id < a {
            b = a;
            a = id;
        } else if id < b {
            b = id;
        }
    }
    [a, b]
}

fn push_duplicate_star_edges<T: WspdTree>(
    tree: &T,
    duplicate_leaves: &[NodeId],
    out: &mut Vec<(Distance, PointId, PointId)>,
) {
    for &leaf in duplicate_leaves {
        let pts = tree.point_slice(leaf);
        if pts.len() >= 2 {
            let hub = pts[0];
            for &p in &pts[1..] {
                let [lo, hi] = ordered_pair(hub, p);
                out.push((0.0, lo, hi));
            }
        }
    }
}

#[inline]
fn ordered_pair(a: PointId, b: PointId) -> [PointId; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

fn validate_stretch(t: f64) -> Result<(), TreeError> {
    if !t.is_finite() || t <= 1.0 {
        return Err(TreeError::InvalidParameter(err_msg!(
            "stretch t must be finite and > 1",
            "stretch t must be finite and > 1, got {t}"
        )));
    }
    Ok(())
}

fn finalize_spanner_edges(
    mut raw: Vec<(Distance, PointId, PointId)>,
    stretch: f64,
) -> SpannerResult {
    raw.sort_unstable_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.total_cmp(&b.0))
    });
    raw.dedup_by(|a, b| a.1 == b.1 && a.2 == b.2);
    raw.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let edges = raw.iter().map(|&(_, u, v)| [u, v]).collect();
    let weights = raw.iter().map(|&(w, _, _)| w).collect();
    SpannerResult {
        edges,
        weights,
        stretch,
    }
}

const MAX_HUBS: usize = 8;

/// Reusable epoch-stamped scratch buffers for bounded admissible metric A\* path queries,
/// accelerated by an $O(n)$-space ring buffer of single-source shortest-path hub vectors.
///
/// Because spanner graphs only ever add edges, any previously computed shortest-path vector
/// $\tilde{D}_h$ from hub $h$ yields a permanently sound upper bound
/// $\delta_G(u, v) \le \tilde{D}_h[u] + \tilde{D}_h[v]$ checked in $O(1)$ before invoking A\*.
struct AStarScratch {
    dist: Vec<Distance>,
    f_score: Vec<Distance>,
    epoch: Vec<u32>,
    cur_epoch: u32,
    heap: BinaryHeap<PairHeapItem>,
    hubs: Vec<Vec<Distance>>,
    next_hub_slot: usize,
    pops_since_hub: usize,
}

impl AStarScratch {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![f64::INFINITY; n],
            f_score: vec![f64::INFINITY; n],
            epoch: vec![0u32; n],
            cur_epoch: 0,
            heap: BinaryHeap::with_capacity(64),
            hubs: Vec::new(),
            next_hub_slot: 0,
            pops_since_hub: 0,
        }
    }

    /// Computes and caches one single-source Dijkstra vector from `hub` in the current graph.
    fn record_hub(&mut self, adj: &[Vec<(PointId, Distance)>], hub: PointId) {
        let n = adj.len();
        let slot = if self.hubs.len() < MAX_HUBS {
            self.hubs.push(vec![f64::INFINITY; n]);
            self.hubs.len() - 1
        } else {
            let s = self.next_hub_slot;
            self.next_hub_slot = (s + 1) % MAX_HUBS;
            self.hubs[s].fill(f64::INFINITY);
            s
        };
        let hdist = &mut self.hubs[slot];
        self.heap.clear();
        hdist[hub as usize] = 0.0;
        self.heap.push(PairHeapItem::node_pair(0.0, hub, 0));
        while let Some(item) = self.heap.pop() {
            let u = item.a as usize;
            if item.dist > hdist[u] {
                continue;
            }
            for &(nb, w) in &adj[u] {
                let nd = item.dist + w;
                let v = nb as usize;
                if nd < hdist[v] {
                    hdist[v] = nd;
                    self.heap.push(PairHeapItem::node_pair(nd, nb, 0));
                }
            }
        }
    }

    #[inline]
    fn next_epoch(&mut self) -> u32 {
        if self.cur_epoch == u32::MAX {
            self.epoch.fill(0);
            self.cur_epoch = 1;
        } else {
            self.cur_epoch += 1;
        }
        self.cur_epoch
    }

    /// Returns `true` iff `adj` contains a path from `src` to `dst` of total weight `<= budget`.
    ///
    /// Uses metric distance $h(x) = d(x, \mathrm{dst})$ as an admissible, consistent A\* heuristic.
    fn has_short_path<T: WspdTree>(
        &mut self,
        tree: &T,
        adj: &[Vec<(PointId, Distance)>],
        dsu: &mut DisjointSet,
        src: PointId,
        dst: PointId,
        budget: Distance,
    ) -> bool {
        if src == dst {
            return budget >= 0.0;
        }
        if dsu.find(src) != dsu.find(dst) {
            return false;
        }
        // Sound O(1) hub upper-bound check: edges are only added, so cached SSSP vectors
        // always satisfy delta_G(src, dst) <= hdist[src] + hdist[dst].
        let (su, du) = (src as usize, dst as usize);
        for hdist in &self.hubs {
            if hdist[su] + hdist[du] <= budget {
                return true;
            }
        }
        let h0 = tree.point_distance(src, tree, dst);
        if h0 > budget {
            return false;
        }
        let ep = self.next_epoch();
        self.heap.clear();
        self.epoch[su] = ep;
        self.dist[su] = 0.0;
        self.f_score[su] = h0;
        self.heap.push(PairHeapItem::node_pair(h0, src, 0));
        let mut pops = 0usize;
        while let Some(item) = self.heap.pop() {
            if item.dist > budget {
                self.pops_since_hub += pops;
                return false;
            }
            if item.a == dst {
                self.pops_since_hub += pops;
                if pops >= 64 && self.pops_since_hub >= (adj.len() / 2).max(128) {
                    self.pops_since_hub = 0;
                    self.record_hub(adj, src);
                }
                return true;
            }
            let u = item.a as usize;
            if item.dist > self.f_score[u] {
                continue;
            }
            pops += 1;
            let g_u = self.dist[u];
            for &(nb, w) in &adj[u] {
                let ng = g_u + w;
                let v = nb as usize;
                let prev = if self.epoch[v] == ep {
                    self.dist[v]
                } else {
                    f64::INFINITY
                };
                if ng < prev {
                    let h = if nb == dst {
                        0.0
                    } else {
                        tree.point_distance(nb, tree, dst)
                    };
                    let nf = ng + h;
                    if nf <= budget {
                        self.epoch[v] = ep;
                        self.dist[v] = ng;
                        self.f_score[v] = nf;
                        self.heap.push(PairHeapItem::node_pair(nf, nb, 0));
                    }
                }
            }
        }
        false
    }
}

fn prune_candidate_edges<T: WspdTree>(
    tree: &T,
    edges: &[[PointId; 2]],
    weights: &[Distance],
    t_prune: f64,
    cert_stretch: f64,
) -> SpannerResult {
    let n = tree.num_points();
    let mut adj: Vec<Vec<(PointId, Distance)>> = vec![Vec::new(); n];
    let mut dsu = DisjointSet::new(n);
    let mut scratch = AStarScratch::new(n);
    let mut kept_e = Vec::with_capacity(n.saturating_mul(3));
    let mut kept_w = Vec::with_capacity(n.saturating_mul(3));
    for (&[u, v], &w) in edges.iter().zip(weights.iter()) {
        if w == 0.0 || !scratch.has_short_path(tree, &adj, &mut dsu, u, v, t_prune * w) {
            adj[u as usize].push((v, w));
            adj[v as usize].push((u, w));
            dsu.union(u, v);
            kept_e.push([u, v]);
            kept_w.push(w);
        }
    }
    SpannerResult {
        edges: kept_e,
        weights: kept_w,
        stretch: cert_stretch,
    }
}

fn greedy_spanner_from_seeds<T: WspdTree>(
    tree: &T,
    t: f64,
    duplicate_leaves: &[NodeId],
    seeds: &[[NodeId; 2]],
) -> SpannerResult {
    let n = tree.num_points();
    if n <= 1 {
        return SpannerResult {
            edges: Vec::new(),
            weights: Vec::new(),
            stretch: t,
        };
    }
    let mut adj: Vec<Vec<(PointId, Distance)>> = vec![Vec::new(); n];
    let mut dsu = DisjointSet::new(n);
    let mut out_edges: Vec<[PointId; 2]> = Vec::with_capacity(n.saturating_mul(3));
    let mut out_weights: Vec<Distance> = Vec::with_capacity(n.saturating_mul(3));

    // Coincident points have zero distance and connect via a zero-weight star first.
    let mut dup_raw = Vec::new();
    push_duplicate_star_edges(tree, duplicate_leaves, &mut dup_raw);
    for (w, u, v) in dup_raw {
        adj[u as usize].push((v, w));
        adj[v as usize].push((u, w));
        dsu.union(u, v);
        out_edges.push([u, v]);
        out_weights.push(w);
    }

    let mut heap: BinaryHeap<PairHeapItem> = BinaryHeap::with_capacity(seeds.len().max(64));
    for &[u, v] in seeds {
        let lb = tree.min_distance(u, tree, v);
        heap.push(PairHeapItem::node_pair(lb, u, v));
    }

    let mut scratch = AStarScratch::new(n);
    let mut child_buf: Vec<NodeId> = Vec::with_capacity(8);

    while let Some(item) = heap.pop() {
        if item.is_point_pair {
            let (u, v, w) = (item.a, item.b, item.dist);
            if !scratch.has_short_path(tree, &adj, &mut dsu, u, v, t * w) {
                adj[u as usize].push((v, w));
                adj[v as usize].push((u, w));
                dsu.union(u, v);
                out_edges.push([u, v]);
                out_weights.push(w);
            }
            continue;
        }

        let (u, v, lb) = (item.a, item.b, item.dist);
        let u_leaf = tree.is_leaf(u);
        let v_leaf = tree.is_leaf(v);
        if u_leaf && v_leaf {
            let pts_u = tree.point_slice(u);
            let pts_v = tree.point_slice(v);
            if pts_u.len() == 1 && pts_v.len() == 1 {
                let [lo, hi] = ordered_pair(pts_u[0], pts_v[0]);
                let w = tree.point_distance(lo, tree, hi);
                if !scratch.has_short_path(tree, &adj, &mut dsu, lo, hi, t * w) {
                    adj[lo as usize].push((hi, w));
                    adj[hi as usize].push((lo, w));
                    dsu.union(lo, hi);
                    out_edges.push([lo, hi]);
                    out_weights.push(w);
                }
            } else {
                for &p in pts_u {
                    for &q in pts_v {
                        let [lo, hi] = ordered_pair(p, q);
                        let w = tree.point_distance(lo, tree, hi);
                        heap.push(PairHeapItem::point_pair(w, lo, hi));
                    }
                }
            }
            continue;
        }

        // Alewijnse–Bouts–ten Brink–Buchin / Bouts–ten Brink–Buchin subtree-pair pruning:
        // when lb > r_u + r_v, every intra-subtree pair (p, rep_u) and (q, rep_v) has already
        // been processed (since d <= r < lb), so delta_G(rep_u, rep_v) <= t * (lb - r_u - r_v)
        // certifies delta_G(p, q) <= t * lb <= t * d(p, q) for ALL (p, q) in u x v.
        let r_sum = tree.representative_radius(u) + tree.representative_radius(v);
        if lb > r_sum {
            let budget = t * (lb - r_sum) * (1.0 - 1e-12);
            let (rep_u, rep_v, d_rep) = tree.representative_distance(u, v);
            if d_rep <= budget && scratch.has_short_path(tree, &adj, &mut dsu, rep_u, rep_v, budget)
            {
                continue;
            }
        }

        child_buf.clear();
        if expand_first(tree, u, v, u_leaf, v_leaf) {
            tree.children(u, &mut child_buf);
            for &c in &child_buf {
                let c_lb = tree.min_distance(c, tree, v);
                heap.push(PairHeapItem::node_pair(c_lb, c, v));
            }
        } else {
            tree.children(v, &mut child_buf);
            for &c in &child_buf {
                let c_lb = tree.min_distance(u, tree, c);
                heap.push(PairHeapItem::node_pair(c_lb, u, c));
            }
        }
    }

    SpannerResult {
        edges: out_edges,
        weights: out_weights,
        stretch: t,
    }
}

/// Min-heap entry for best-first pair refinement (reversed ordering for `BinaryHeap`).
#[derive(Debug, Clone, Copy)]
struct PairHeapItem {
    dist: Distance,
    a: u32,
    b: u32,
    is_point_pair: bool,
}

impl PairHeapItem {
    #[inline]
    fn node_pair(lb: Distance, u: NodeId, v: NodeId) -> Self {
        Self {
            dist: lb,
            a: u,
            b: v,
            is_point_pair: false,
        }
    }

    #[inline]
    fn point_pair(dist: Distance, p: PointId, q: PointId) -> Self {
        Self {
            dist,
            a: p,
            b: q,
            is_point_pair: true,
        }
    }
}

// Reversed so BinaryHeap pops smallest distance first; on ties pop resolved point pairs
// after unexpanded node pairs (or before if identical distance? Wait: popping node pairs
// with equal lower bound first ensures no equal-distance pair with smaller IDs is skipped).
impl_total_ord!(PairHeapItem, |a, b| b
    .dist
    .total_cmp(&a.dist)
    .then_with(|| b.is_point_pair.cmp(&a.is_point_pair))
    .then_with(|| b.a.cmp(&a.a))
    .then_with(|| b.b.cmp(&a.b)));
