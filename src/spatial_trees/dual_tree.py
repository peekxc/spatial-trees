"""Contains generic dual-tree proximity queries and Taylor FMM kernel summations."""

from __future__ import annotations

import math
from typing import Literal

from numpy.typing import ArrayLike

from ._core import (
    dual_covertree_knn,
    dual_covertree_radius,
    dual_greedytree_knn,
    dual_greedytree_radius,
    dual_kdtree_knn,
    dual_kdtree_radius,
    dual_quadtree_kernel_sum_scalar,
    dual_quadtree_kernel_sum_vector,
    dual_quadtree_knn,
    dual_quadtree_radius,
)
from .covertree import CoverTree
from .greedy_tree import GreedyTree
from .kdtree import KdTree
from .quadtree import (
    KernelSpec,
    QuadTree,
    _normalize_weights,
    _resolve_kernel,
    _validate_nonneg,
)
from .split_tree import SplitTree
from .types import (
    DualKernelResult,
    KnnResult,
    RadiusGraph,
    TraversalOrderName,
    TraversalStats,
)
from .utility import ensure

type SpatialTree = KdTree | CoverTree | GreedyTree | SplitTree | QuadTree
type LocalOrder = Literal[0, 1]

_VALID_TRAVERSALS = frozenset({"dfs", "best_first", "bfs"})


def _validate_tree_pair(query_tree: SpatialTree, target: SpatialTree) -> None:
    same_type = type(query_tree) is type(target)
    ensure(
        same_type,
        f"query_tree ({type(query_tree).__name__}) and ref_tree ({type(target).__name__}) "
        "must have the same tree type",
    )
    ensure(
        query_tree.metric == target.metric,
        f"query_tree metric {query_tree.metric!r} does not match ref_tree {target.metric!r}",
    )
    ensure(
        query_tree.dim == target.dim,
        f"query_tree dim {query_tree.dim} does not match ref_tree dim {target.dim}",
    )
    if query_tree.metric == "precomputed":
        ensure(
            query_tree is target,
            "precomputed trees only support monochromatic dual-tree queries",
        )


def _validate_traversal(traversal: str) -> None:
    msg = f"traversal must be 'dfs', 'best_first', or 'bfs', got {traversal!r}"
    ensure(traversal in _VALID_TRAVERSALS, msg)


def dual_knn(
    query_tree: SpatialTree,
    ref_tree: SpatialTree | None = None,
    *,
    k: int = 1,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
    eps: float = 0.0,
    exclude_self: bool = False,
) -> KnnResult:
    """Compute monochromatic or bichromatic $k$-nearest neighbors via dual-tree search.

    This function traverses a query tree and a reference tree jointly, pruning pairs
    of subtrees whose minimum inter-node distance exceeds the query subtree's active
    $k$-th neighbor upper bound.

    Args:
        query_tree: Spatial or metric tree indexing the query point set.
        ref_tree: Optional reference tree (defaults to ``query_tree`` when omitted).
        k: Requested number of nearest neighbors per query point.
        traversal: Node-pair visit order (``"dfs"``, ``"best_first"``, or ``"bfs"``).
        pruning: Whether dual-tree pruning rules are enabled.
        eps: Non-negative relative approximation factor (``0.0`` guarantees exact output).
        exclude_self: Skip pairs with identical point indices (monochromatic queries).

    Returns:
        [KnnResult][spatial_trees.types.KnnResult] with populated traversal diagnostics.

    See Also:
        [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph],
        [mst][spatial_trees.mst.mst]

    References:
        - Curtin, R. R., March, W. B., Ram, P., Anderson, D. V., Gray, A. G., &
          Isbell, C. L. (2013). *Tree-independent dual-tree algorithms*. ICML.
    """
    ensure(k >= 0, f"k must be non-negative, got {k}")
    eps_f = float(eps)
    eps_ok = math.isfinite(eps_f) and eps_f >= 0.0
    ensure(eps_ok, f"eps must be finite and non-negative, got {eps}")
    _validate_traversal(traversal)
    target = query_tree if ref_tree is None else ref_tree
    _validate_tree_pair(query_tree, target)

    cfg = (traversal, pruning, eps_f, exclude_self)
    if isinstance(query_tree, KdTree) and isinstance(target, KdTree):
        indices, distances, raw_stats = dual_kdtree_knn(query_tree._core, target._core, k, cfg)
    elif isinstance(query_tree, QuadTree) and isinstance(target, QuadTree):
        indices, distances, raw_stats = dual_quadtree_knn(query_tree._core, target._core, k, cfg)
    elif isinstance(query_tree, GreedyTree) and isinstance(target, GreedyTree):
        indices, distances, raw_stats = dual_greedytree_knn(query_tree._core, target._core, k, cfg)
    elif isinstance(query_tree, SplitTree) and isinstance(target, SplitTree):
        indices, distances, raw_stats = query_tree._core.dual_knn(target._core, k, cfg)
    else:
        assert isinstance(query_tree, CoverTree) and isinstance(target, CoverTree)
        indices, distances, raw_stats = dual_covertree_knn(query_tree._core, target._core, k, cfg)
    return KnnResult(
        indices=indices,
        distances=distances,
        stats=TraversalStats(*raw_stats),
    )


def dual_radius_graph(
    query_tree: SpatialTree,
    ref_tree: SpatialTree | None = None,
    *,
    radius: float,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
    exclude_self: bool = False,
) -> RadiusGraph:
    """Compute a monochromatic or bichromatic closed-ball neighbor graph via dual-tree search.

    This function finds every pair $(q, r)$ satisfying $d(q, r) \\le \\text{radius}$ and
    emits a sorted compressed sparse row graph, pruning disjoint subtrees and accepting
    fully contained subtree pairs directly.

    Args:
        query_tree: Spatial or metric tree indexing the query point set.
        ref_tree: Optional reference tree (defaults to ``query_tree`` when omitted).
        radius: Non-negative closed search radius (may be ``math.inf``).
        traversal: Node-pair visit order (``"dfs"``, ``"best_first"``, or ``"bfs"``).
        pruning: Whether dual-tree pruning and whole-subtree acceptance are enabled.
        exclude_self: Skip pairs with identical point indices (monochromatic graphs).

    Returns:
        [RadiusGraph][spatial_trees.types.RadiusGraph] with populated traversal diagnostics.
    """
    r = float(radius)
    rad_ok = (not math.isnan(r)) and r >= 0.0
    ensure(rad_ok, f"radius must be non-negative and non-NaN, got {radius}")
    _validate_traversal(traversal)
    target = query_tree if ref_tree is None else ref_tree
    _validate_tree_pair(query_tree, target)

    cfg = (traversal, pruning, 0.0, exclude_self)
    if isinstance(query_tree, KdTree) and isinstance(target, KdTree):
        indptr, indices, data, raw_stats = dual_kdtree_radius(
            query_tree._core, target._core, r, cfg
        )
    elif isinstance(query_tree, QuadTree) and isinstance(target, QuadTree):
        indptr, indices, data, raw_stats = dual_quadtree_radius(
            query_tree._core, target._core, r, cfg
        )
    elif isinstance(query_tree, GreedyTree) and isinstance(target, GreedyTree):
        indptr, indices, data, raw_stats = dual_greedytree_radius(
            query_tree._core, target._core, r, cfg
        )
    elif isinstance(query_tree, SplitTree) and isinstance(target, SplitTree):
        indptr, indices, data, raw_stats = query_tree._core.dual_radius(target._core, r, cfg)
    else:
        assert isinstance(query_tree, CoverTree) and isinstance(target, CoverTree)
        indptr, indices, data, raw_stats = dual_covertree_radius(
            query_tree._core, target._core, r, cfg
        )
    pts = query_tree.structure().points if ref_tree is None and query_tree.dim == 2 else None
    return RadiusGraph(
        indptr=indptr,
        indices=indices,
        data=data,
        stats=TraversalStats(*raw_stats),
        points=pts,
    )


def dual_kernel_sum(
    query_tree: QuadTree,
    ref_tree: QuadTree | None = None,
    *,
    kernel: KernelSpec = "inverse_square",
    order: LocalOrder = 1,
    theta: float = 0.5,
    eps: float = 1e-3,
    bandwidth: float = 1.0,
    weights: ArrayLike | None = None,
    traversal: TraversalOrderName = "dfs",
    pruning: bool = True,
    exclude_self: bool | None = None,
    m2p_threshold: int = 4,
) -> DualKernelResult:
    """Evaluate a planar kernel sum via three-pass dual-tree Taylor FMM traversal.

    This function evaluates built-in vector or scalar kernels between a target
    [QuadTree][spatial_trees.quadtree.QuadTree] and a source tree in $O(m + n)$
    post-build time. Source summaries propagate bottom-up, the generic dual-tree
    engine accumulates cell-to-cell local Taylor models whenever
    $(s_u + s_v) / \\|c_u - c_v\\|_2 < \\theta$, and a downward target-tree pass shifts
    and evaluates those local polynomials at leaf targets.

    Args:
        query_tree: Planar [QuadTree][spatial_trees.quadtree.QuadTree] indexing target points.
        ref_tree: Optional source tree (defaults to ``query_tree`` when omitted).
        kernel: Kernel descriptor object or built-in kernel name.
        order: Local target Taylor model order (``0`` constant or ``1`` linear).
        theta: Non-negative two-sided opening angle (``0.0`` forces exact leaf ``P2P``).
        eps: Regularization length $\\varepsilon \\ge 0$ when ``kernel`` is passed as a string.
        bandwidth: Positive bandwidth $h > 0$ when ``kernel`` is passed as a string.
        weights: Optional ``(n,)`` source weights overriding ``ref_tree.weights``.
        traversal: Node-pair visit order (``"dfs"``, ``"best_first"``, or ``"bfs"``).
        pruning: Whether far-field cell acceptance is enabled (``False`` forces exact ``P2P``).
        exclude_self: Skip identical point indices (defaults to ``True`` when ``ref_tree is None``).
        m2p_threshold: Maximum target leaf size for hybrid direct ``M2P``
            (``0`` forces pure ``M2L``).

    Returns:
        [DualKernelResult][spatial_trees.types.DualKernelResult] with sums and interaction counts.

    See Also:
        [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut],
        [dual_knn][spatial_trees.dual_tree.dual_knn],
        [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph]

    References:
        - Yokota, R. (2012). *An FMM based on dual tree traversal for many-core architectures*.
          arXiv:1209.3516.
        - Greengard, L., & Rokhlin, V. (1987). *A fast algorithm for particle simulations*.
          Journal of Computational Physics, 73(2), 325–348.
    """
    ensure(isinstance(query_tree, QuadTree), "query_tree must be a QuadTree")
    target = query_tree if ref_tree is None else ref_tree
    ensure(isinstance(target, QuadTree), "ref_tree must be a QuadTree")
    th = _validate_nonneg(theta, "theta")
    ensure(order in (0, 1), f"order must be 0 or 1, got {order!r}")
    ensure(m2p_threshold >= 0, f"m2p_threshold must be non-negative, got {m2p_threshold}")
    _validate_traversal(traversal)
    kernel_name, is_vec, param = _resolve_kernel(kernel, eps, bandwidth)

    src = target.weights if weights is None else _normalize_weights(weights, target.n_points)
    assert src is not None
    skip_self = (ref_tree is None) if exclude_self is None else exclude_self
    k_cfg = (kernel_name, int(order), th, param)
    t_cfg = (traversal, pruning, skip_self, m2p_threshold)

    if is_vec:
        vals, raw = dual_quadtree_kernel_sum_vector(
            query_tree._core, target._core, src, k_cfg, t_cfg
        )
    else:
        vals, raw = dual_quadtree_kernel_sum_scalar(
            query_tree._core, target._core, src, k_cfg, t_cfg
        )
    p2p_n, m2l_n, m2p_n, raw_trav = raw
    return DualKernelResult(
        values=vals,
        p2p_evals=p2p_n,
        m2l_evals=m2l_n,
        m2p_evals=m2p_n,
        stats=TraversalStats(*raw_trav),
    )
