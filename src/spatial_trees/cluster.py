"""Contains cluster trees, Robust Single Linkage, generic FOSC, and HDBSCAN clustering."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .covertree import CoverTree
from .dual_tree import SpatialTree
from .greedy_tree import GreedyTree
from .kdtree import KdTree
from .metrics import MetricSpec, Minkowski, MutualReachability
from .mst import mst
from .quadtree import QuadTree
from .split_tree import SplitTree
from .types import Distances, Indices, MstResult, Points, as_points, validate_choice
from .utility import ensure, validate_positive_finite

type ClusterInput = SpatialTree | ArrayLike
type PairConstraint = tuple[int, int]
type ClusterSelection = Literal["eom", "leaf"]
type ClusterObjective = Callable[[CondensedNode, CondensedTree], float]


@dataclass(frozen=True)
class DendrogramLayout:
    """Plottable coordinates and leaf ordering of a binary cluster dendrogram.

    Attributes:
        leaves: ``(n,)`` input point indices ordered left-to-right along the dendrogram axis.
        icoord: ``(n - 1, 4)`` horizontal U-connector coordinates for each merge step.
        dcoord: ``(n - 1, 4)`` vertical merge-height coordinates for each merge step.
        heights: ``(n - 1,)`` merge distances in ascending order.
        sizes: ``(n - 1,)`` cluster cardinalities formed at each merge step.
    """

    leaves: Indices
    icoord: Points
    dcoord: Points
    heights: Distances
    sizes: Indices


@dataclass(frozen=True)
class CondensedTreeLayout:
    """Plottable coordinates for an HDBSCAN condensed cluster tree.

    Attributes:
        cluster_ids: ``(m,)`` condensed cluster identifiers in layout order.
        x_centers: ``(m,)`` normalized horizontal center coordinates in ``[0, 1]``.
        birth_lambdas: ``(m,)`` birth density scales $\\lambda_{\\text{birth}}$.
        death_lambdas: ``(m,)`` split or maximum fallout density scales.
        sizes: ``(m,)`` initial cluster cardinalities at birth.
        split_bars: ``(s, 3)`` horizontal split bars ``[x_left, x_right, split_lambda]``.
        profiles: Per-cluster ``(k_i, 2)`` arrays ``[lambda, remaining_size]`` for tapered ribbons.
        max_lambda: Maximum density scale represented in the layout.
    """

    cluster_ids: Indices
    x_centers: Distances
    birth_lambdas: Distances
    death_lambdas: Distances
    sizes: Indices
    split_bars: Points
    profiles: tuple[Points, ...]
    max_lambda: float


@dataclass(frozen=True)
class CondensedNode:
    """Single cluster node inside a condensed density hierarchy.

    Attributes:
        cluster_id: Non-negative condensed cluster identifier (``0`` is the root).
        parent: Parent cluster identifier (``-1`` for the root).
        children: Child cluster identifiers formed when this cluster splits.
        birth_lambda: Density scale $\\lambda_{\\text{birth}} = 1 / w$ at which this cluster forms.
        split_lambda: Density scale at which this cluster splits into children (``0.0`` for leaves).
        points: Direct member point indices that fall out of this cluster before any split.
        lambdas: Density scales $\\lambda_p(x)$ at which each direct member falls out.
        size: Total number of descendant points belonging to this cluster at birth.
    """

    cluster_id: int
    parent: int
    children: tuple[int, ...]
    birth_lambda: float
    split_lambda: float
    points: Indices
    lambdas: Distances
    size: int


@dataclass(frozen=True)
class CondensedTree:
    """Condensed density-based cluster tree pruning splits below ``min_cluster_size``.

    This container stores the compact hierarchy produced from a single-linkage or
    mutual-reachability merge tree, enabling generic FOSC optimal cluster extraction
    (Campello et al., 2013) under arbitrary additive quality objectives and pairwise
    constraints.

    Attributes:
        n_points: Number of input points.
        min_cluster_size: Minimum cluster cardinality retained as a distinct split.
        nodes: Ordered tuple of [CondensedNode][spatial_trees.cluster.CondensedNode] entries.
        points: Optional ``(n_points, d)`` coordinates carried from the parent hierarchy.
    """

    n_points: int
    min_cluster_size: int
    nodes: tuple[CondensedNode, ...]
    points: Points | None = None

    def descendant_points(self, cluster_id: int) -> Indices:
        """Return all point indices contained in the subtree rooted at ``cluster_id``."""
        parts: list[Indices] = []
        stack = [cluster_id]
        while stack:
            cid = stack.pop()
            node = self.nodes[cid]
            if node.points.size > 0:
                parts.append(node.points)
            stack.extend(node.children)
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(parts)

    def stability(self, cluster_id: int) -> float:
        """Return the HDBSCAN excess-of-mass stability $S(C)$ of ``cluster_id``."""
        return eom_stability(self.nodes[cluster_id], self)

    def to_layout(self) -> CondensedTreeLayout:
        """Compute horizontal placement and tapered size-vs-density profiles for visualization."""
        return _build_condensed_layout(self)

    def extract_fosc(
        self,
        *,
        objective: ClusterObjective | None = None,
        must_link: Sequence[PairConstraint] | None = None,
        cannot_link: Sequence[PairConstraint] | None = None,
        allow_single_cluster: bool = False,
    ) -> ClusterResult:
        """Extract an optimal flat partition via FOSC (Campello et al., 2013).

        Args:
            objective: Additive per-cluster quality function ``(node, tree) -> float``;
                defaults to [eom_stability][spatial_trees.cluster.eom_stability].
            must_link: Optional sequence of ``(i, j)`` pairs encouraged to share a cluster.
            cannot_link: Optional sequence of ``(i, j)`` pairs encouraged to be separated.
            allow_single_cluster: Permit selecting the single root cluster when ``True``.

        Returns:
            [ClusterResult][spatial_trees.cluster.ClusterResult] with optimal flat labels.
        """
        return fosc(
            self,
            objective=objective,
            must_link=must_link,
            cannot_link=cannot_link,
            allow_single_cluster=allow_single_cluster,
        )


@dataclass(frozen=True)
class ClusterHierarchy:
    """Single-linkage or mutual-reachability cluster tree built from an exact MST.

    This container encodes Hartigan's cluster tree (and Chaudhuri–Dasgupta's Robust
    Single Linkage hierarchy) in SciPy-compatible ``(n - 1, 4)`` linkage form, supporting
    level-set cuts, dendrogram export, and condensed-tree extraction.

    Attributes:
        n_points: Number of clustered observations.
        linkage: ``(n - 1, 4)`` linkage matrix ``[left, right, distance, size]``.
        mst_result: Underlying [MstResult][spatial_trees.types.MstResult].
        points: Optional ``(n_points, d)`` coordinates attached for visualization.
    """

    n_points: int
    linkage: Points
    mst_result: MstResult
    points: Points | None = None
    k: int | None = None
    alpha: float = 1.0
    metric: MetricSpec = "euclidean"
    p: float | None = None

    def to_linkage(self) -> Points:
        """Return a copy of the SciPy-compatible ``(n - 1, 4)`` linkage matrix."""
        return self.linkage.copy()

    def to_dendrogram(self) -> DendrogramLayout:
        """Compute left-to-right leaf order and U-connector coordinates for dendrogram plotting."""
        return _build_dendrogram_layout(self.n_points, self.linkage)

    def density_heights(self, *, dim: int | None = None) -> Distances:
        """Convert merge distances into empirical $k$-NN density levels $\\hat{p}_k(w)$.

        When the hierarchy was built with neighbor count $k$ in ambient dimension $d$,
        each merge distance $w$ maps to $\\hat{p}_k(w) = k / (n\\, v_d\\, w^d)$ where
        $v_d = \\pi^{d/2} / \\Gamma(d/2 + 1)$ is the unit $d$-ball volume. Otherwise,
        this falls back to inverse distance $1 / w$.
        """
        if self.linkage.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        w = np.maximum(self.linkage[:, 2], 1e-12)
        eff_dim = (
            dim
            if dim is not None
            else (
                int(self.points.shape[1])
                if self.points is not None and self.points.ndim == 2
                else None
            )
        )
        if self.k is not None and eff_dim is not None and self.n_points > 0:
            vd = (math.pi ** (0.5 * eff_dim)) / math.gamma(0.5 * eff_dim + 1.0)
            eff_k = float(max(self.k - 1, 1))
            return eff_k / (float(self.n_points) * vd * np.power(w, eff_dim))
        return 1.0 / w

    def cut(self, threshold: float, *, min_cluster_size: int = 1) -> Indices:
        """Slice the cluster tree at distance ``threshold`` (density level $1 / \\text{threshold}$).

        Connected components smaller than ``min_cluster_size`` are labeled ``-1`` (noise).

        Args:
            threshold: Maximum merge distance retained in the level-set partition.
            min_cluster_size: Minimum component size kept as a cluster.

        Returns:
            ``(n_points,)`` integer cluster labels (``-1`` for noise).
        """
        ensure(threshold >= 0.0, f"threshold must be non-negative, got {threshold}")
        ensure(min_cluster_size >= 1, f"min_cluster_size must be >= 1, got {min_cluster_size}")
        return _cut_mst(
            self.n_points,
            self.mst_result.edges,
            self.mst_result.weights,
            threshold,
            min_cluster_size,
        )

    def condense(self, min_cluster_size: int = 15) -> CondensedTree:
        """Condense the binary merge tree by pruning splits smaller than ``min_cluster_size``."""
        ensure(min_cluster_size >= 2, f"min_cluster_size must be >= 2, got {min_cluster_size}")
        return _condense_linkage(self.n_points, self.linkage, min_cluster_size, self.points)

    def prune(
        self,
        *,
        scale_ratio: float | None = None,
        epsilon: float | None = None,
        min_cluster_size: int = 1,
    ) -> CondensedTree:
        """Prune spurious branches via Chaudhuri–Dasgupta–Kpotufe–von Luxburg reconnection.

        This method implements the density-contrast reconnection rule of Kpotufe and
        von Luxburg (2011) and Chaudhuri et al. (2014). Unlike cardinality-based
        [condense][spatial_trees.cluster.ClusterHierarchy.condense], a branch is
        reconnected into its sibling whenever its density peak fails to protrude past
        the merge level by the specified contrast threshold, independent of sample count.

        Args:
            scale_ratio: Multiplicative radius threshold $\\tilde{\\alpha} \\ge 1$; a branch
                with tightest radius $r_{\\min}$ merging at $w \\le \\tilde{\\alpha}\\, r_{\\min}$
                is reconnected (default ``1.25`` when ``epsilon`` is ``None``).
            epsilon: Additive density-contrast threshold $\\tilde{\\epsilon} \\ge 0$ on the
                $k$-NN density scale $\\hat{p}_k$; a branch with peak protrusion
                $\\hat{\\lambda}_{\\max} - \\hat{\\lambda}_{\\text{merge}} \\le \\tilde{\\epsilon}$
                is reconnected.
            min_cluster_size: Optional cardinality floor applied alongside contrast pruning
                (default ``1`` for pure size-independent pruning).

        Returns:
            Pruned [CondensedTree][spatial_trees.cluster.CondensedTree] retaining salient splits.

        References:
            - Kpotufe, S., & von Luxburg, U. (2011). *Pruning nearest neighbor cluster
              trees*. ICML, 225–232.
            - Chaudhuri, K., Dasgupta, S., Kpotufe, S., & von Luxburg, U. (2014).
              *Consistent procedures for cluster tree estimation and pruning*. IEEE
              Transactions on Information Theory, 60(12), 7900–7912.
        """
        ensure(
            not (scale_ratio is not None and epsilon is not None),
            "specify at most one of scale_ratio or epsilon",
        )
        ensure(min_cluster_size >= 1, f"min_cluster_size must be >= 1, got {min_cluster_size}")
        if epsilon is not None:
            ensure(epsilon >= 0.0, f"epsilon must be non-negative, got {epsilon}")
            return _prune_linkage(self, None, float(epsilon), min_cluster_size)
        ratio = 1.25 if scale_ratio is None else float(scale_ratio)
        ensure(ratio >= 1.0, f"scale_ratio must be >= 1.0, got {ratio}")
        return _prune_linkage(self, ratio, None, min_cluster_size)


@dataclass(frozen=True)
class ClusterResult:
    """Output of optimal hierarchical cluster extraction (FOSC / HDBSCAN).

    Attributes:
        labels: ``(n_points,)`` flat cluster identifiers (``-1`` for unclustered noise).
        selected_clusters: Tuple of selected condensed cluster IDs forming an antichain.
        scores: ``(n_clusters,)`` objective scores evaluated on every condensed cluster.
        condensed: Underlying [CondensedTree][spatial_trees.cluster.CondensedTree].
        hierarchy: Optional parent [ClusterHierarchy][spatial_trees.cluster.ClusterHierarchy].
    """

    labels: Indices
    selected_clusters: tuple[int, ...]
    scores: Distances
    condensed: CondensedTree
    hierarchy: ClusterHierarchy | None = None

    @property
    def n_clusters(self) -> int:
        """Return the number of discovered non-noise clusters."""
        return len(self.selected_clusters)


def eom_stability(node: CondensedNode, tree: CondensedTree) -> float:
    """Compute the HDBSCAN excess-of-mass stability $S(C)$ of a condensed cluster.

    This objective integrates cluster membership mass over density scale $\\lambda = 1 / w$
    from the cluster's birth $\\lambda_{\\text{birth}}(C)$ until each member falls out or
    the cluster splits into child clusters.
    """
    direct = float(np.sum(np.maximum(node.lambdas - node.birth_lambda, 0.0)))
    child_mass = sum(tree.nodes[c].size for c in node.children)
    split_contrib = float(child_mass) * max(node.split_lambda - node.birth_lambda, 0.0)
    return direct + split_contrib


def leaf_objective(node: CondensedNode, _tree: CondensedTree) -> float:
    """Assign unit score to leaf clusters and zero to internal clusters (leaf extraction)."""
    return 1.0 if not node.children else 0.0


def _dsu_find(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = int(parent[x])
    return x


def _linkage_from_mst(n: int, edges: Indices, weights: Distances) -> Points:
    """Convert sorted ``(n - 1, 2)`` MST edges into a SciPy-compatible ``(n - 1, 4)`` linkage."""
    if n <= 1:
        return np.zeros((0, 4), dtype=np.float64)
    parent = np.arange(n, dtype=np.int64)
    size = np.ones(n, dtype=np.int64)
    root_of = np.arange(n, dtype=np.int64)
    linkage = np.empty((n - 1, 4), dtype=np.float64)
    for step in range(n - 1):
        ru = _dsu_find(parent, int(edges[step, 0]))
        rv = _dsu_find(parent, int(edges[step, 1]))
        left, right = int(root_of[ru]), int(root_of[rv])
        if left > right:
            left, right = right, left
        merged = int(size[ru] + size[rv])
        linkage[step, 0] = float(left)
        linkage[step, 1] = float(right)
        linkage[step, 2] = float(weights[step])
        linkage[step, 3] = float(merged)
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        size[ru] = merged
        root_of[ru] = n + step
    return linkage


def _cut_mst(
    n: int,
    edges: Indices,
    weights: Distances,
    threshold: float,
    min_cluster_size: int,
) -> Indices:
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    parent = np.arange(n, dtype=np.int64)
    for (u, v), w in zip(edges, weights, strict=True):
        if float(w) > threshold:
            break
        ru, rv = _dsu_find(parent, int(u)), _dsu_find(parent, int(v))
        if ru != rv:
            parent[rv] = ru
    roots = np.array([_dsu_find(parent, i) for i in range(n)], dtype=np.int64)
    uniq, counts = np.unique(roots, return_counts=True)
    remap: dict[int, int] = {}
    cid = 0
    for r, cnt in zip(uniq.tolist(), counts.tolist(), strict=True):
        if cnt >= min_cluster_size:
            remap[r] = cid
            cid += 1
    return np.array([remap.get(int(r), -1) for r in roots], dtype=np.int64)


def _subtree_leaves(n: int, linkage: Points, root: int) -> list[int]:
    out: list[int] = []
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur < n:
            out.append(cur)
        else:
            row = linkage[cur - n]
            stack.append(int(row[1]))
            stack.append(int(row[0]))
    return out


def _node_size(n: int, linkage: Points, nid: int) -> int:
    return 1 if nid < n else int(linkage[nid - n, 3])


class _CondenseState:
    def __init__(self, n: int) -> None:
        self.parents: list[int] = [-1]
        self.children: list[list[int]] = [[]]
        self.births: list[float] = [0.0]
        self.splits: list[float] = [0.0]
        self.pts_buf: list[list[int]] = [[]]
        self.lam_buf: list[list[float]] = [[]]
        self.sizes: list[int] = [n]

    def add_child(self, parent: int, lam: float, size: int) -> int:
        new_id = len(self.parents)
        self.parents.append(parent)
        self.children.append([])
        self.births.append(lam)
        self.splits.append(0.0)
        self.pts_buf.append([])
        self.lam_buf.append([])
        self.sizes.append(size)
        self.children[parent].append(new_id)
        return new_id

    def drop_points(self, cid: int, dropped: list[int], lam: float) -> None:
        self.pts_buf[cid].extend(dropped)
        self.lam_buf[cid].extend([lam] * len(dropped))

    def to_nodes(self) -> tuple[CondensedNode, ...]:
        return tuple(
            CondensedNode(
                cluster_id=i,
                parent=self.parents[i],
                children=tuple(self.children[i]),
                birth_lambda=self.births[i],
                split_lambda=self.splits[i],
                points=np.asarray(self.pts_buf[i], dtype=np.int64),
                lambdas=np.asarray(self.lam_buf[i], dtype=np.float64),
                size=self.sizes[i],
            )
            for i in range(len(self.parents))
        )


def _condense_linkage(
    n: int,
    linkage: Points,
    min_cluster_size: int,
    points: Points | None,
) -> CondensedTree:
    if n == 0:
        return CondensedTree(0, min_cluster_size, (), points)
    if n < min_cluster_size:
        root = CondensedNode(
            0, -1, (), 0.0, 0.0, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.float64), n
        )
        return CondensedTree(n, min_cluster_size, (root,), points)

    st = _CondenseState(n)
    stack: list[tuple[int, int]] = [(2 * n - 2, 0)]
    while stack:
        nid, cid = stack.pop()
        if nid < n:
            st.drop_points(cid, [nid], st.births[cid])
            continue
        row = linkage[nid - n]
        lo, hi = int(row[0]), int(row[1])
        lam = 1.0 / max(float(row[2]), 1e-12)
        l_sz, r_sz = _node_size(n, linkage, lo), _node_size(n, linkage, hi)
        l_big, r_big = l_sz >= min_cluster_size, r_sz >= min_cluster_size
        if l_big and r_big:
            st.splits[cid] = lam
            stack.append((lo, st.add_child(cid, lam, l_sz)))
            stack.append((hi, st.add_child(cid, lam, r_sz)))
        elif l_big or r_big:
            big, small = (lo, hi) if l_big else (hi, lo)
            st.drop_points(cid, _subtree_leaves(n, linkage, small), lam)
            stack.append((big, cid))
        else:
            st.drop_points(cid, _subtree_leaves(n, linkage, nid), lam)
    return CondensedTree(n, min_cluster_size, st.to_nodes(), points)


def _constraint_scores(
    tree: CondensedTree,
    must_link: Sequence[PairConstraint],
    cannot_link: Sequence[PairConstraint],
) -> Distances:
    """Compute Campello et al. (2013) semi-supervised constraint satisfaction gamma(C)."""
    m = len(tree.nodes)
    scores = np.zeros(m, dtype=np.float64)
    if not must_link and not cannot_link:
        return scores
    for cid in range(m):
        members = set(tree.descendant_points(cid).tolist())
        sat = 0.0
        for u, v in must_link:
            in_u, in_v = u in members, v in members
            if in_u and in_v:
                sat += 1.0
        for u, v in cannot_link:
            in_u, in_v = u in members, v in members
            if in_u != in_v:
                sat += 0.5
        scores[cid] = sat
    return scores


def _deselect_subtree(selected: list[bool], tree: CondensedTree, root: int) -> None:
    stack = list(tree.nodes[root].children)
    while stack:
        cur = stack.pop()
        selected[cur] = False
        stack.extend(tree.nodes[cur].children)


def _assign_selected_labels(tree: CondensedTree, selected: tuple[int, ...]) -> Indices:
    labels = np.full(tree.n_points, -1, dtype=np.int64)
    for lbl, cid in enumerate(selected):
        pts = tree.descendant_points(cid)
        if pts.size > 0:
            labels[pts] = lbl
    return labels


def _build_dendrogram_layout(n: int, linkage: Points) -> DendrogramLayout:
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        e4 = np.zeros((0, 4), dtype=np.float64)
        return DendrogramLayout(empty, e4, e4, np.zeros(0, dtype=np.float64), empty)
    if n == 1:
        e4 = np.zeros((0, 4), dtype=np.float64)
        return DendrogramLayout(
            np.array([0], dtype=np.int64),
            e4,
            e4,
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )
    leaves = _subtree_leaves(n, linkage, 2 * n - 2)
    x_pos = np.empty(2 * n - 1, dtype=np.float64)
    y_pos = np.zeros(2 * n - 1, dtype=np.float64)
    for slot, leaf in enumerate(leaves):
        x_pos[leaf] = float(slot)
    icoord = np.empty((n - 1, 4), dtype=np.float64)
    dcoord = np.empty((n - 1, 4), dtype=np.float64)
    for step in range(n - 1):
        lo, hi = int(linkage[step, 0]), int(linkage[step, 1])
        h = float(linkage[step, 2])
        xl, xr = float(x_pos[lo]), float(x_pos[hi])
        icoord[step] = (xl, xl, xr, xr)
        dcoord[step] = (float(y_pos[lo]), h, h, float(y_pos[hi]))
        x_pos[n + step] = 0.5 * (xl + xr)
        y_pos[n + step] = h
    return DendrogramLayout(
        leaves=np.asarray(leaves, dtype=np.int64),
        icoord=icoord,
        dcoord=dcoord,
        heights=linkage[:, 2].copy(),
        sizes=linkage[:, 3].astype(np.int64),
    )


def _condensed_x_centers(tree: CondensedTree) -> np.ndarray:
    """Assign leaf-weighted horizontal centers in [0, 1] for all condensed nodes."""
    m = len(tree.nodes)
    x_pos = np.zeros(m, dtype=np.float64)
    leaves: list[int] = []
    stack = [0]
    while stack:
        cid = stack.pop()
        kids = tree.nodes[cid].children
        if not kids:
            leaves.append(cid)
        else:
            stack.extend(reversed(kids))
    weights = np.array([max(1, tree.nodes[c].size) for c in leaves], dtype=np.float64)
    total = float(np.sum(weights))
    cursor = 0.0
    for cid, w in zip(leaves, weights, strict=True):
        x_pos[cid] = (cursor + 0.5 * float(w)) / total
        cursor += float(w)
    for cid in range(m - 1, -1, -1):
        kids = tree.nodes[cid].children
        if kids:
            x_pos[cid] = float(np.mean([x_pos[k] for k in kids]))
    return x_pos


def _condensed_node_profile(node: CondensedNode, tree: CondensedTree) -> tuple[Points, float]:
    """Build the step-wise ``[lambda, remaining_size]`` taper profile for one condensed node."""
    cur_size = float(node.size)
    rows: list[tuple[float, float]] = [(node.birth_lambda, cur_size)]
    if node.lambdas.size > 0:
        order = np.argsort(node.lambdas, kind="mergesort")
        sorted_lam = node.lambdas[order]
        uniq, counts = np.unique(sorted_lam, return_counts=True)
        for lv, cnt in zip(uniq, counts, strict=True):
            lf = max(float(lv), node.birth_lambda)
            rows.append((lf, cur_size))
            cur_size = max(0.0, cur_size - float(cnt))
            rows.append((lf, cur_size))
    if node.children:
        death = max(node.split_lambda, rows[-1][0])
        child_mass = float(sum(tree.nodes[k].size for k in node.children))
        rows.append((death, child_mass))
    else:
        death = rows[-1][0]
    return np.asarray(rows, dtype=np.float64), death


def _build_condensed_layout(tree: CondensedTree) -> CondensedTreeLayout:
    m = len(tree.nodes)
    if m == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return CondensedTreeLayout(
            empty_i, empty_f, empty_f, empty_f, empty_i, np.zeros((0, 3), dtype=np.float64), (), 1.0
        )
    x_centers = _condensed_x_centers(tree)
    births = np.array([nd.birth_lambda for nd in tree.nodes], dtype=np.float64)
    sizes = np.array([nd.size for nd in tree.nodes], dtype=np.int64)
    deaths = np.zeros(m, dtype=np.float64)
    profiles: list[Points] = []
    bars: list[tuple[float, float, float]] = []
    for cid, nd in enumerate(tree.nodes):
        prof, death = _condensed_node_profile(nd, tree)
        profiles.append(prof)
        deaths[cid] = death
        if nd.children:
            xs = [float(x_centers[k]) for k in nd.children]
            bars.append((min(xs), max(xs), nd.split_lambda))
    max_lam = float(np.max(deaths)) if deaths.size > 0 else 1.0
    if max_lam <= 0.0:
        max_lam = 1.0
    split_bars = np.asarray(bars, dtype=np.float64) if bars else np.zeros((0, 3), dtype=np.float64)
    return CondensedTreeLayout(
        cluster_ids=np.arange(m, dtype=np.int64),
        x_centers=x_centers,
        birth_lambdas=births,
        death_lambdas=deaths,
        sizes=sizes,
        split_bars=split_bars,
        profiles=tuple(profiles),
        max_lambda=max_lam,
    )


def _prefer_parent(
    parent_g: float,
    sub_g: float,
    parent_j: float,
    sub_j: float,
    has_constraints: bool,
) -> bool:
    if not has_constraints:
        return parent_j >= sub_j
    if parent_g > sub_g + 1e-12:
        return True
    return abs(parent_g - sub_g) <= 1e-12 and parent_j >= sub_j


def _fosc_dp(
    condensed: CondensedTree,
    base: Distances,
    gamma: Distances,
    *,
    has_constraints: bool,
    allow_single_cluster: bool,
) -> tuple[int, ...]:
    m = len(condensed.nodes)
    tot_j, tot_g = base.copy(), gamma.copy()
    selected = [not node.children for node in condensed.nodes]
    stop = -1 if allow_single_cluster else 0
    for cid in range(m - 1, stop, -1):
        kids = condensed.nodes[cid].children
        if not kids:
            continue
        sub_g = float(sum(tot_g[k] for k in kids))
        sub_j = float(sum(tot_j[k] for k in kids))
        if _prefer_parent(tot_g[cid], sub_g, tot_j[cid], sub_j, has_constraints):
            selected[cid] = True
            _deselect_subtree(selected, condensed, cid)
        else:
            selected[cid] = False
            tot_g[cid], tot_j[cid] = sub_g, sub_j
    if not allow_single_cluster and m > 1:
        selected[0] = False
    return tuple(i for i, keep in enumerate(selected) if keep)


def fosc(
    condensed: CondensedTree,
    *,
    objective: ClusterObjective | None = None,
    must_link: Sequence[PairConstraint] | None = None,
    cannot_link: Sequence[PairConstraint] | None = None,
    allow_single_cluster: bool = False,
    hierarchy: ClusterHierarchy | None = None,
) -> ClusterResult:
    """Solve Campello et al.'s (2013) FOSC optimal cluster extraction on a condensed tree.

    This function implements the bottom-up dynamic program of the Framework for Optimal
    Selection of Clusters (FOSC) for any additive per-cluster quality objective $J(C)$
    and optional semi-supervised must-link and cannot-link pairwise constraints.

    Args:
        condensed: Input [CondensedTree][spatial_trees.cluster.CondensedTree].
        objective: Per-cluster score ``(node, tree) -> float`` (defaults to HDBSCAN
            [eom_stability][spatial_trees.cluster.eom_stability]).
        must_link: Optional sequence of ``(i, j)`` pairs encouraged to co-cluster.
        cannot_link: Optional sequence of ``(i, j)`` pairs encouraged to separate.
        allow_single_cluster: Allow selecting the root cluster when ``True``.
        hierarchy: Optional parent [ClusterHierarchy][spatial_trees.cluster.ClusterHierarchy].

    Returns:
        [ClusterResult][spatial_trees.cluster.ClusterResult] containing the optimal antichain
        of clusters and flat labels.

    References:
        - Campello, R. J. G. B., Moulavi, D., Zimek, A., & Sander, J. (2013). *A framework
          for semi-supervised and unsupervised optimal extraction of clusters from
          hierarchies*. Data Mining and Knowledge Discovery, 27(3), 344–371.
    """
    m = len(condensed.nodes)
    if m == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        return ClusterResult(empty_i, (), np.zeros(0, dtype=np.float64), condensed, hierarchy)

    obj = eom_stability if objective is None else objective
    ml = tuple(must_link) if must_link else ()
    cl = tuple(cannot_link) if cannot_link else ()
    has_constraints = bool(ml or cl)
    base = np.array([float(obj(node, condensed)) for node in condensed.nodes], dtype=np.float64)
    gamma = _constraint_scores(condensed, ml, cl) if has_constraints else np.zeros(m)
    chosen = _fosc_dp(
        condensed,
        base,
        gamma,
        has_constraints=has_constraints,
        allow_single_cluster=allow_single_cluster,
    )
    labels = _assign_selected_labels(condensed, chosen)
    return ClusterResult(labels, chosen, base, condensed, hierarchy)


def _compute_core_distances(
    data: ClusterInput,
    k: int,
    metric: MetricSpec,
    p: float | None,
) -> Distances:
    if isinstance(data, (KdTree, CoverTree, GreedyTree, QuadTree, SplitTree)):
        pts = data.points
    else:
        pts = as_points(data, name="points")
    lp_names = {
        "euclidean",
        "l2",
        "manhattan",
        "cityblock",
        "l1",
        "chebyshev",
        "linf",
        "max",
        "minkowski",
        "lp",
    }
    lp = isinstance(metric, Minkowski) or (
        isinstance(metric, str) and metric.strip().lower() in lp_names
    )
    tree = KdTree(pts, metric=metric, p=p) if lp else CoverTree(pts, metric=metric, p=p)
    eff_k = min(k, len(pts))
    return np.ascontiguousarray(tree.query_knn(pts, k=eff_k).distances[:, -1], dtype=np.float64)


def cluster_tree(
    data: ClusterInput,
    *,
    k: int | None = None,
    alpha: float = 1.0,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
) -> ClusterHierarchy:
    """Build Hartigan's single-linkage or Chaudhuri–Dasgupta Robust Single Linkage cluster tree.

    When ``k`` is ``None``, this function builds the exact classical single-linkage cluster
    tree from the minimum spanning tree of ``data``. When ``k >= 1``, it builds the
    $\\alpha$-scaled mutual-reachability cluster tree ($d_{\\text{mreach}, k, \\alpha}(x, y)
    = \\max\\{c_k(x), c_k(y), \\alpha\\, d(x, y)\\}$).

    Args:
        data: Point array ``(n, d)`` or prebuilt spatial/metric tree.
        k: Core-distance neighbor count (including self); ``None`` gives single linkage.
        alpha: Scaling factor $0 < \\alpha \\le 1$ for Robust Single Linkage (default ``1.0``).
        metric: Base metric specification.
        p: Optional Minkowski order when ``metric="minkowski"``.

    Returns:
        [ClusterHierarchy][spatial_trees.cluster.ClusterHierarchy] with linkage and MST.

    References:
        - Hartigan, J. A. (1981). *Consistency of single linkage for high-density clusters*.
          Journal of the American Statistical Association, 76(374), 388–394.
        - Chaudhuri, K., & Dasgupta, S. (2010). *Rates of convergence for the cluster tree*.
          Advances in Neural Information Processing Systems (NeurIPS), 343–351.
    """
    a_val = validate_positive_finite(alpha, "alpha")
    ensure(a_val <= 1.0, f"alpha must be in (0, 1], got {alpha}")
    if k is None:
        res = mst(data, metric=metric, p=p)
    elif abs(a_val - 1.0) <= 1e-12:
        ensure(k >= 1, f"k must be >= 1, got {k}")
        res = mst(data, metric=MutualReachability(k=k, base=metric, p=p))
    else:
        ensure(k >= 1, f"k must be >= 1, got {k}")
        core = _compute_core_distances(data, k, metric, p)
        scaled = mst(data, metric=MutualReachability(core_distances=core / a_val, base=metric, p=p))
        res = MstResult(scaled.edges, scaled.weights * a_val, scaled.stats, scaled.points)

    pts = res.points if res.points is not None else _extract_points(data)
    n = int(res.edges.shape[0] + 1) if res.edges.size > 0 else pts.shape[0]
    linkage = _linkage_from_mst(n, res.edges, res.weights)
    return ClusterHierarchy(
        n_points=n,
        linkage=linkage,
        mst_result=res,
        points=pts,
        k=k,
        alpha=a_val,
        metric=metric,
        p=p,
    )


def _extract_points(data: ClusterInput) -> Points:
    if isinstance(data, (KdTree, CoverTree, GreedyTree, QuadTree, SplitTree)):
        return data.points
    return as_points(data, name="points")


def rsl(
    data: ClusterInput,
    *,
    k: int = 5,
    alpha: float = 1.0,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
) -> ClusterHierarchy:
    """Build the Chaudhuri–Dasgupta Robust Single Linkage cluster hierarchy.

    This convenience wrapper calls [cluster_tree][spatial_trees.cluster.cluster_tree] with
    explicit core-distance smoothing ``k`` and distance scaling ``alpha``.
    """
    return cluster_tree(data, k=k, alpha=alpha, metric=metric, p=p)


def hdbscan(
    data: ClusterInput,
    *,
    min_cluster_size: int = 15,
    min_samples: int | None = None,
    alpha: float = 1.0,
    selection: ClusterSelection = "eom",
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    must_link: Sequence[PairConstraint] | None = None,
    cannot_link: Sequence[PairConstraint] | None = None,
    allow_single_cluster: bool = False,
) -> ClusterResult:
    """Cluster points via HDBSCAN as an instance of FOSC over a mutual-reachability tree.

    Args:
        data: Point array ``(n, d)`` or prebuilt spatial/metric tree.
        min_cluster_size: Minimum number of points forming a distinct condensed cluster.
        min_samples: Core-distance neighbor count (including self); defaults to
            ``min_cluster_size``.
        alpha: Robust Single Linkage distance scaling factor in ``(0, 1]``.
        selection: Unsupervised FOSC objective: ``"eom"`` (excess-of-mass stability) or
            ``"leaf"``.
        metric: Base metric specification (any metric supported by ``mst``).
        p: Optional Minkowski order when ``metric="minkowski"``.
        must_link: Optional semi-supervised must-link pairwise constraints.
        cannot_link: Optional semi-supervised cannot-link pairwise constraints.
        allow_single_cluster: Permit returning a single root cluster when ``True``.

    Returns:
        [ClusterResult][spatial_trees.cluster.ClusterResult] with flat labels, condensed
        tree, and full [ClusterHierarchy][spatial_trees.cluster.ClusterHierarchy].

    References:
        - Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-based
          clustering based on hierarchical density estimates*. PAKDD, 160–172.
        - Campello, R. J. G. B., Moulavi, D., Zimek, A., & Sander, J. (2013). *A framework
          for semi-supervised and unsupervised optimal extraction of clusters from
          hierarchies*. Data Mining and Knowledge Discovery, 27(3), 344–371.
    """
    validate_choice(selection, ClusterSelection, "selection")
    k = min_cluster_size if min_samples is None else min_samples
    hierarchy = cluster_tree(data, k=k, alpha=alpha, metric=metric, p=p)
    condensed = hierarchy.condense(min_cluster_size=min_cluster_size)
    obj = eom_stability if selection == "eom" else leaf_objective
    return fosc(
        condensed,
        objective=obj,
        must_link=must_link,
        cannot_link=cannot_link,
        allow_single_cluster=allow_single_cluster,
        hierarchy=hierarchy,
    )


def _density_from_radii(
    radii: Distances,
    n: int,
    k: int | None,
    dim: int | None,
) -> Distances:
    """Convert radii to empirical $k$-NN density $\\hat{p}_k(r) = k / (n v_d r^d)$ or $1/r$."""
    safe = np.maximum(radii, 1e-12)
    if k is not None and dim is not None and n > 0:
        vd = (math.pi ** (0.5 * dim)) / math.gamma(0.5 * dim + 1.0)
        eff_k = float(max(k - 1, 1))
        return eff_k / (float(n) * vd * np.power(safe, dim))
    return 1.0 / safe


def _leaf_birth_radii(hierarchy: ClusterHierarchy) -> Distances:
    """Return each point's birth radius $r_k(x)$ (or minimum incident MST weight)."""
    n = hierarchy.n_points
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if hierarchy.k is not None and hierarchy.points is not None:
        return _compute_core_distances(hierarchy.points, hierarchy.k, hierarchy.metric, hierarchy.p)
    radii = np.full(n, np.inf, dtype=np.float64)
    edges, weights = hierarchy.mst_result.edges, hierarchy.mst_result.weights
    if edges.size > 0:
        np.minimum.at(radii, edges[:, 0], weights)
        np.minimum.at(radii, edges[:, 1], weights)
    radii[~np.isfinite(radii)] = 0.0
    return radii


def _subtree_peak_radii(n: int, linkage: Points, leaf_r: Distances) -> Distances:
    """Compute the tightest (minimum) leaf birth radius in every merge-tree subtree."""
    min_r = np.empty(2 * n - 1, dtype=np.float64)
    min_r[:n] = leaf_r
    for step in range(n - 1):
        lo, hi = int(linkage[step, 0]), int(linkage[step, 1])
        min_r[n + step] = min(float(min_r[lo]), float(min_r[hi]))
    return min_r


def _is_salient_branch(
    child: int,
    merge_w: float,
    merge_lam: float,
    n: int,
    linkage: Points,
    min_r: Distances,
    max_lam: Distances,
    scale_ratio: float | None,
    epsilon: float | None,
    min_cluster_size: int,
) -> bool:
    if _node_size(n, linkage, child) < min_cluster_size:
        return False
    if scale_ratio is not None:
        return merge_w > scale_ratio * float(min_r[child])
    eps = 0.0 if epsilon is None else epsilon
    return float(max_lam[child]) - merge_lam > eps


def _hierarchy_dim(hierarchy: ClusterHierarchy) -> int | None:
    pts = hierarchy.points
    return int(pts.shape[1]) if pts is not None and pts.ndim == 2 else None


def _prune_linkage(
    hierarchy: ClusterHierarchy,
    scale_ratio: float | None,
    epsilon: float | None,
    min_cluster_size: int,
) -> CondensedTree:
    """Apply Kpotufe–von Luxburg / Chaudhuri et al. (2014) level-set reconnection pruning."""
    n, linkage = hierarchy.n_points, hierarchy.linkage
    if n == 0:
        return CondensedTree(0, min_cluster_size, (), hierarchy.points)
    if n == 1:
        root = CondensedNode(0, -1, (), 0.0, 0.0, np.array([0], dtype=np.int64), np.zeros(1), 1)
        return CondensedTree(1, min_cluster_size, (root,), hierarchy.points)

    dim = _hierarchy_dim(hierarchy)
    min_r = _subtree_peak_radii(n, linkage, _leaf_birth_radii(hierarchy))
    max_lam = _density_from_radii(min_r, n, hierarchy.k, dim)
    merge_lams = _density_from_radii(linkage[:, 2], n, hierarchy.k, dim)

    def _salient(child: int, w: float, lam: float) -> bool:
        return _is_salient_branch(
            child, w, lam, n, linkage, min_r, max_lam, scale_ratio, epsilon, min_cluster_size
        )

    st = _CondenseState(n)
    stack: list[tuple[int, int]] = [(2 * n - 2, 0)]
    while stack:
        nid, cid = stack.pop()
        if nid < n:
            st.drop_points(cid, [nid], float(max_lam[nid]))
            continue
        lo, hi = int(linkage[nid - n, 0]), int(linkage[nid - n, 1])
        w, lam = float(linkage[nid - n, 2]), float(merge_lams[nid - n])
        l_ok, r_ok = _salient(lo, w, lam), _salient(hi, w, lam)
        if l_ok and r_ok:
            st.splits[cid] = lam
            stack.append((lo, st.add_child(cid, lam, _node_size(n, linkage, lo))))
            stack.append((hi, st.add_child(cid, lam, _node_size(n, linkage, hi))))
        elif l_ok or r_ok:
            big, small = (lo, hi) if l_ok else (hi, lo)
            st.drop_points(cid, _subtree_leaves(n, linkage, small), lam)
            stack.append((big, cid))
        else:
            st.drop_points(cid, _subtree_leaves(n, linkage, nid), lam)
    return CondensedTree(n, min_cluster_size, st.to_nodes(), hierarchy.points)


@dataclass(frozen=True)
class DensityClusterTree:
    """Exact superlevel-set cluster tree $\\mathcal{T}(p)$ of a 1D density function $p(x)$.

    This structure records the modes and minimax saddle merges of a 1D probability
    density evaluated on a sorted domain grid, supporting level-set interval queries,
    exact pairwise merge heights, and side-by-side SVG visualization via
    [to_svg][spatial_trees.display.to_svg].

    Attributes:
        x: ``(g,)`` sorted 1D domain grid coordinates.
        density: ``(g,)`` non-negative density values $p(x)$.
        mode_x: ``(m,)`` mode coordinates sorted left-to-right.
        mode_heights: ``(m,)`` peak density values $p(x_j)$ at each mode.
        merges: ``(m - 1, 4)`` merge events ``[left_id, right_id, merge_lambda, saddle_x]``
            ordered from highest to lowest saddle density.
        slice_level: Optional reference density level $\\lambda_0$ highlighted when plotting.
    """

    x: Distances
    density: Distances
    mode_x: Distances
    mode_heights: Distances
    merges: Points
    slice_level: float | None = None

    def level_set_intervals(self, level: float) -> list[tuple[float, float]]:
        """Return connected intervals ``(a, b)`` of upper level set $\\mathcal{L}_p(\\lambda)$."""
        x, p = self.x, self.density
        above = p >= level
        intervals: list[tuple[float, float]] = []
        g = x.size
        i = 0
        while i < g:
            if not above[i]:
                i += 1
                continue
            start = i
            while i + 1 < g and above[i + 1]:
                i += 1
            end = i
            a = float(x[start])
            if start > 0 and p[start] > p[start - 1]:
                t = (level - float(p[start - 1])) / float(p[start] - p[start - 1])
                a = float(x[start - 1]) + t * float(x[start] - x[start - 1])
            b = float(x[end])
            if end + 1 < g and p[end] > p[end + 1]:
                t = (float(p[end]) - level) / float(p[end] - p[end + 1])
                b = float(x[end]) + t * float(x[end + 1] - x[end])
            intervals.append((a, b))
            i += 1
        return intervals

    def merge_height_matrix(self, xs: ArrayLike) -> Points:
        """Evaluate exact pairwise merge heights $m_p(x_i, x_j)$ for 1D sample coordinates."""
        pts = np.asarray(xs, dtype=np.float64).ravel()
        n = pts.size
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)
        vals = np.interp(pts, self.x, self.density)
        order = np.argsort(pts, kind="mergesort")
        s_pts = pts[order]
        s_vals = vals[order]
        # Minimum of p(x) on every adjacent interval [s_pts[i], s_pts[i+1]]
        adj = np.minimum(s_vals[:-1], s_vals[1:])
        for i in range(n - 1):
            lo_idx = int(np.searchsorted(self.x, s_pts[i], side="right"))
            hi_idx = int(np.searchsorted(self.x, s_pts[i + 1], side="left"))
            if hi_idx > lo_idx:
                adj[i] = min(float(adj[i]), float(np.min(self.density[lo_idx:hi_idx])))
        mat_s = np.empty((n, n), dtype=np.float64)
        for i in range(n):
            mat_s[i, i] = s_vals[i]
            cur = float(s_vals[i])
            for j in range(i + 1, n):
                cur = min(cur, float(adj[j - 1]))
                mat_s[i, j] = cur
                mat_s[j, i] = cur
        inv = np.empty(n, dtype=np.int64)
        inv[order] = np.arange(n)
        return mat_s[np.ix_(inv, inv)]


def _sweep_1d_superlevel(
    x: Distances,
    p: Distances,
) -> tuple[list[int], list[tuple[int, int, float, float]]]:
    """Sweep grid indices in descending density order to extract modes and saddle merges."""
    g = x.size
    order = np.lexsort((np.arange(g), -p))
    parent = np.arange(g, dtype=np.int64)
    active = np.zeros(g, dtype=bool)
    comp_node = np.full(g, -1, dtype=np.int64)
    peaks: list[int] = []
    raw_merges: list[tuple[int, int, float, float]] = []
    next_internal = 0

    for idx_val in order.tolist():
        active[idx_val] = True
        left_on = idx_val > 0 and bool(active[idx_val - 1])
        right_on = idx_val + 1 < g and bool(active[idx_val + 1])
        if not left_on and not right_on:
            comp_node[idx_val] = len(peaks)
            peaks.append(idx_val)
        elif left_on and not right_on:
            rl = _dsu_find(parent, idx_val - 1)
            parent[idx_val] = rl
        elif right_on and not left_on:
            rr = _dsu_find(parent, idx_val + 1)
            parent[idx_val] = rr
        else:
            rl = _dsu_find(parent, idx_val - 1)
            rr = _dsu_find(parent, idx_val + 1)
            parent[idx_val] = rl
            if rl != rr:
                nl, nr = int(comp_node[rl]), int(comp_node[rr])
                raw_merges.append((nl, nr, float(p[idx_val]), float(x[idx_val])))
                parent[rr] = rl
                comp_node[rl] = -(next_internal + 1)
                next_internal += 1
    return peaks, raw_merges


def density_cluster_tree(
    x: ArrayLike,
    density: ArrayLike,
    *,
    slice_level: float | None = None,
) -> DensityClusterTree:
    """Compute the exact superlevel-set cluster tree $\\mathcal{T}(p)$ of a 1D density $p(x)$.

    Args:
        x: ``(g,)`` 1D grid coordinates (must contain at least two points).
        density: ``(g,)`` non-negative density values evaluated at ``x``.
        slice_level: Optional density threshold $\\lambda_0$ to highlight when visualized.

    Returns:
        [DensityClusterTree][spatial_trees.cluster.DensityClusterTree] encoding all modes,
        minimax saddle merges, and level-set intervals.
    """
    xg = np.asarray(x, dtype=np.float64).ravel()
    pg = np.asarray(density, dtype=np.float64).ravel()
    ensure(xg.size >= 2, f"x must contain at least 2 points, got {xg.size}")
    ensure(pg.size == xg.size, f"density length {pg.size} must match x length {xg.size}")
    ensure(bool(np.all(pg >= 0.0)), "density values must be non-negative")
    order = np.argsort(xg, kind="mergesort")
    xg, pg = xg[order], pg[order]

    peaks, raw_merges = _sweep_1d_superlevel(xg, pg)
    m = len(peaks)
    peak_order = sorted(range(m), key=lambda j: float(xg[peaks[j]]))
    old_to_new = {old: new for new, old in enumerate(peak_order)}
    mode_x = np.array([float(xg[peaks[old]]) for old in peak_order], dtype=np.float64)
    mode_h = np.array([float(pg[peaks[old]]) for old in peak_order], dtype=np.float64)

    def _remap(nid: int) -> int:
        return old_to_new[nid] if nid >= 0 else m + (-nid - 1)

    merges = np.zeros((len(raw_merges), 4), dtype=np.float64)
    for step, (nl, nr, lam, sx) in enumerate(raw_merges):
        merges[step] = (float(_remap(nl)), float(_remap(nr)), lam, sx)
    return DensityClusterTree(xg, pg, mode_x, mode_h, merges, slice_level)


def merge_heights(hierarchy: ClusterHierarchy, *, density_scale: bool = False) -> Points:
    """Compute the pairwise merge-height matrix $m_{\\mathcal{T}}(x_i, x_j)$ of a cluster tree.

    Following Eldridge, Belkin, and Wang (2015), $m_{\\mathcal{T}}(x_i, x_j)$ is the height
    of the lowest cluster containing both $x_i$ and $x_j$—measured either in linkage
    distance units or on the $k$-NN density scale $\\hat{p}_k(w)$.

    Args:
        hierarchy: Input [ClusterHierarchy][spatial_trees.cluster.ClusterHierarchy].
        density_scale: When ``True``, convert heights to empirical $k$-NN density levels
            via [density_heights][spatial_trees.cluster.ClusterHierarchy.density_heights].

    Returns:
        ``(n, n)`` symmetric matrix of pairwise merge heights.

    References:
        - Eldridge, J., Belkin, M., & Wang, Y. (2015). *Beyond Hartigan consistency:
          merge distortion metric for hierarchical clustering*. COLT, PMLR 40:588–606.
    """
    n = hierarchy.n_points
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if density_scale:
        dim = (
            int(hierarchy.points.shape[1])
            if hierarchy.points is not None and hierarchy.points.ndim == 2
            else None
        )
        diag = _density_from_radii(_leaf_birth_radii(hierarchy), n, hierarchy.k, dim)
        heights = hierarchy.density_heights(dim=dim)
    else:
        diag = np.zeros(n, dtype=np.float64)
        heights = hierarchy.linkage[:, 2]

    mat = np.zeros((n, n), dtype=np.float64)
    np.fill_diagonal(mat, diag)
    members: list[list[int]] = [[i] for i in range(n)]
    for step in range(n - 1):
        lo, hi = int(hierarchy.linkage[step, 0]), int(hierarchy.linkage[step, 1])
        h_val = float(heights[step])
        ml, mr = members[lo], members[hi]
        mat[np.ix_(ml, mr)] = h_val
        mat[np.ix_(mr, ml)] = h_val
        members.append(ml + mr)
    return mat


def merge_distortion(
    hierarchy: ClusterHierarchy,
    reference: ClusterHierarchy | DensityClusterTree | Points,
    *,
    density_scale: bool = True,
) -> float:
    """Compute the Eldridge–Belkin–Wang (2015) merge distortion distance $d_M$.

    This metric evaluates $\\max_{i, j} |m_1(x_i, x_j) - m_2(x_i, x_j)|$ between
    an empirical cluster hierarchy and a reference hierarchy, an exact 1D
    [DensityClusterTree][spatial_trees.cluster.DensityClusterTree], or a precomputed
    ``(n, n)`` merge-height matrix.

    Args:
        hierarchy: Empirical [ClusterHierarchy][spatial_trees.cluster.ClusterHierarchy].
        reference: Reference hierarchy, exact 1D density tree, or ``(n, n)`` height matrix.
        density_scale: Measure merge heights on the empirical $k$-NN density scale
            (default ``True`` to match true density heights).

    Returns:
        Non-negative scalar merge distortion $d_M$.

    References:
        - Eldridge, J., Belkin, M., & Wang, Y. (2015). *Beyond Hartigan consistency:
          merge distortion metric for hierarchical clustering*. COLT, PMLR 40:588–606.
    """
    m_emp = merge_heights(hierarchy, density_scale=density_scale)
    if isinstance(reference, ClusterHierarchy):
        m_ref = merge_heights(reference, density_scale=density_scale)
    elif isinstance(reference, DensityClusterTree):
        pts = hierarchy.points
        ensure(
            pts is not None and pts.shape[1] == 1,
            "DensityClusterTree reference requires 1D points attached to hierarchy",
        )
        if pts is None:
            msg = "DensityClusterTree reference requires 1D points attached to hierarchy"
            raise ValueError(msg)
        m_ref = reference.merge_height_matrix(pts[:, 0])
    else:
        m_ref = np.asarray(reference, dtype=np.float64)
    ensure(
        m_emp.shape == m_ref.shape,
        f"merge-height shapes {m_emp.shape} and {m_ref.shape} must match",
    )
    if m_emp.size == 0:
        return 0.0
    return float(np.max(np.abs(m_emp - m_ref)))
