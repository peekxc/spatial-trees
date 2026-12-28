"""Contains exact greedy permutations and binary hereditary greedy trees."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _GreedyTree, py_greedy_permutation
from .metrics import MetricSpec, normalize_cover_metric, parse_metric_name
from .types import (
    GreedyMethodName,
    GreedyPermutation,
    GreedyTreeStructure,
    Indices,
    KnnResult,
    LayoutName,
    Points,
    RadiusGraph,
    as_points,
    as_precomputed_distances,
    knn_search,
    radius_search,
    validate_choice,
)
from .utility import ensure, validate_radius


def _validate_build_opts(method: str, approx: float) -> float:
    validate_choice(method, GreedyMethodName, "method")
    a = float(approx)
    ensure(math.isfinite(a) and a >= 1.0, f"approx must be finite and >= 1.0, got {approx}")
    return a


class GreedyTree:
    """Binary hereditary ball tree built over an exact greedy permutation.

    This class constructs the $2n - 1$ node binary greedy tree of Chubet, Parikh, Sheehy,
    and Sheth (SOSA 2023) over an arbitrary metric space (Euclidean, $L_p$, cosine, or
    precomputed distances), supporting exact and $(1 + \\varepsilon)$-approximate $k$-NN,
    radius queries, dual-tree traversals, Dual-Tree Borůvka MST, and instant $r$-net
    prefix extraction.

    Args:
        points: ``(n, d)`` numeric coordinates.
        metric: Metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        start: Zero-based index of the initial seed point $p_0$ (ignored when ``n == 0``).
        layout: Arena memory layout (``"dfs"``, ``"bfs"``, or cache-oblivious ``"veb"``).
        method: Permutation builder (``"auto"``, ``"gonzalez"``, ``"clarkson"``, or ``"fvm"``).
        approx: Approximation factor $\\alpha \\ge 1.0$ (``1.0`` produces an exact greedy
            permutation; tree covering balls remain exact for queries at all values).

    See Also:
        [greedy_permutation][spatial_trees.greedy_tree.greedy_permutation],
        [CoverTree][spatial_trees.covertree.CoverTree],
        [KdTree][spatial_trees.kdtree.KdTree]

    References:
        - Chubet, O. A., Parikh, P., Sheehy, D. R., & Sheth, S. S. (2023). *Proximity
          search in the greedy tree*. Symposium on Simplicity in Algorithms (SOSA), 332–342.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        start: int = 0,
        layout: LayoutName = "dfs",
        method: GreedyMethodName = "auto",
        approx: float = 1.0,
    ) -> None:
        pts = as_points(points, name="points")
        metric_name, order = normalize_cover_metric(metric, p=p)
        validate_choice(layout, LayoutName, "layout")
        approx_f = _validate_build_opts(method, approx)
        if pts.shape[0] > 0:
            ensure(0 <= start < pts.shape[0], f"start index {start} out of range")
        self._core = _GreedyTree(
            pts,
            metric=metric_name,
            p=order,
            start=start,
            layout=layout,
            method=method,
            approx=approx_f,
        )

    @classmethod
    def from_precomputed(
        cls,
        distances: ArrayLike,
        *,
        n_points: int | None = None,
        start: int = 0,
        layout: LayoutName = "dfs",
        method: GreedyMethodName = "auto",
        approx: float = 1.0,
    ) -> GreedyTree:
        """Build a greedy tree from a square ``(n, n)`` or condensed distance matrix.

        Args:
            distances: Symmetric non-negative distance matrix or condensed upper triangle.
            n_points: Optional point count disambiguating ``n=0`` vs ``n=1`` when condensed.
            start: Zero-based seed point index $p_0$.
            layout: Arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``).
            method: Permutation builder (``"auto"``, ``"gonzalez"``, ``"clarkson"``, or ``"fvm"``).
            approx: Approximation factor $\\alpha \\ge 1.0$.

        Returns:
            Constructed [GreedyTree][spatial_trees.greedy_tree.GreedyTree] over the finite metric.
        """
        validate_choice(layout, LayoutName, "layout")
        approx_f = _validate_build_opts(method, approx)
        arr, n = as_precomputed_distances(distances, n_points=n_points)
        n_total = arr.shape[0] if n is None else n
        if n_total > 0:
            ensure(0 <= start < n_total, f"start index {start} out of range")
        inst = cls.__new__(cls)
        if n is None:
            inst._core = _GreedyTree.from_square(
                arr, start=start, layout=layout, method=method, approx=approx_f
            )
        else:
            inst._core = _GreedyTree.from_condensed(
                n, arr, start=start, layout=layout, method=method, approx=approx_f
            )
        return inst

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this greedy tree."""
        return (
            f"GreedyTree(n_points={self.n_points}, dim={self.dim}, metric={self.metric!r}, "
            f"n_nodes={self.n_nodes}, height={self.height}, layout={self.layout!r})"
        )

    def __getstate__(self) -> tuple[str, object, int, str, int, float, str]:
        start = int(self.prefix_net(1)[0]) if self.n_points > 0 else 0
        condensed = self._core.condensed_distances()
        if condensed is not None:
            return (
                "precomputed",
                condensed,
                self.n_points,
                self.metric,
                start,
                self.approx,
                self.layout,
            )
        return ("coords", self.points, self.n_points, self.metric, start, self.approx, self.layout)

    def __setstate__(self, state: tuple[str, object, int, str, int, float, str]) -> None:
        kind, payload, n_points, metric_str, start, approx, layout = state
        if kind == "precomputed":
            self._core = _GreedyTree.from_condensed(
                n_points,
                np.asarray(payload, dtype=np.float64),
                start=start,
                layout=layout,
                approx=approx,
            )
        else:
            metric_name, order = parse_metric_name(metric_str)
            self._core = _GreedyTree(
                np.asarray(payload, dtype=np.float64),
                metric=metric_name,
                p=order,
                start=start,
                layout=layout,
                approx=approx,
            )

    @property
    def n_points(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the ambient coordinate dimensionality (``0`` for precomputed metrics)."""
        return self._core.dim

    @property
    def n_nodes(self) -> int:
        """Return the number of nodes in the binary arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum tree depth."""
        return self._core.height

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier."""
        return self._core.metric

    @property
    def layout(self) -> str:
        """Return the current arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``)."""
        return self._core.layout

    @property
    def approx(self) -> float:
        """Return the permutation approximation factor $\\alpha \\ge 1.0$."""
        return self._core.approx

    @property
    def points(self) -> Points:
        """Return stored ``(n, d)`` coordinates (empty for precomputed spaces)."""
        return self._core.points()

    @property
    def root_radius(self) -> float:
        """Return the exact covering radius of the root ball (``0.0`` when $n \\le 1$)."""
        return self._core.root_radius

    @property
    def permutation(self) -> GreedyPermutation:
        """Return the exact [GreedyPermutation][spatial_trees.types.GreedyPermutation]."""
        order, preds, radii = self._core.permutation()
        return GreedyPermutation(order=order, predecessors=preds, radii=radii)

    def compact(self, layout: LayoutName = "veb") -> GreedyTree:
        """Reorder the binary node arena into ``"dfs"``, ``"bfs"``, or ``"veb"`` layout.

        Args:
            layout: Target contiguous arena ordering.

        Returns:
            This greedy tree instance for chaining.
        """
        validate_choice(layout, LayoutName, "layout")
        self._core.compact(layout)
        return self

    def prefix_net(self, k: int) -> Indices:
        """Return the first ``k`` point indices of the greedy permutation (an exact $r_k$-net).

        Args:
            k: Requested prefix length ($k \\ge 0$).

        Returns:
            1D ``int64`` array of length ``min(k, n_points)``.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        return self._core.prefix_net(k)

    def net_at_radius(self, radius: float) -> Indices:
        """Return the maximal greedy prefix whose insertion radii are all $\\ge \\text{radius}$.

        Args:
            radius: Non-negative scale threshold.

        Returns:
            1D ``int64`` array of landmark point indices forming a covering net at ``radius``.
        """
        return self._core.net_at_radius(validate_radius(radius))

    def query_knn(self, queries: ArrayLike, k: int = 1, *, eps: float = 0.0) -> KnnResult:
        """Find exact or $(1 + \\varepsilon)$-approximate $k$ nearest neighbors per query.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            k: Number of nearest neighbors requested per query.
            eps: Non-negative relative approximation factor (``0.0`` guarantees exact output).

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] with neighbor indices and distances.
        """
        ensure(self.metric != "precomputed", "use dual_knn on precomputed GreedyTree instances")
        return knn_search(self._core.query_knn, queries, k, self.dim, eps)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all reference points within closed metric radius ``radius`` of each query.

        Args:
            queries: ``(m, d)`` query coordinates.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing sorted CSR neighbors.
        """
        ensure(self.metric != "precomputed", "use dual_radius_graph on precomputed GreedyTree")
        return RadiusGraph(*radius_search(self._core.query_radius, queries, radius, self.dim))

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count reference points within closed metric radius ``radius`` per query.

        This method uses whole-ball acceptance to count enclosed subtrees in $O(1)$ time
        without materializing CSR neighbor arrays.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` array of neighbor counts per query row.
        """
        ensure(self.metric != "precomputed", "count_radius is unsupported on precomputed trees")
        return radius_search(self._core.count_radius, queries, radius, self.dim)

    def verify_invariants(self) -> None:
        """Verify greedy monotonicity, predecessor distances, hereditary centers, and ball cover."""
        self._core.verify_invariants()

    def structure(self) -> GreedyTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        meta, arrays = self._core.structure()
        return GreedyTreeStructure(*meta, *arrays)


def greedy_permutation(
    points: ArrayLike,
    *,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    start: int = 0,
    method: GreedyMethodName = "auto",
    approx: float = 1.0,
    max_points: int | None = None,
    min_radius: float | None = None,
) -> GreedyPermutation:
    """Compute an exact or $\\alpha$-approximate greedy permutation of ``points``.

    This function returns the greedy ordering, predecessor map, and monotonically
    non-increasing insertion radii directly without constructing a tree arena.

    Args:
        points: ``(n, d)`` numeric coordinates.
        metric: Metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        start: Zero-based index of the initial seed point $p_0$.
        method: Permutation builder (``"auto"``, ``"gonzalez"``, ``"clarkson"``, or ``"fvm"``).
        approx: Approximation factor $\\alpha \\ge 1.0$ (``1.0`` guarantees an exact ordering).
        max_points: Optional prefix length cap stopping traversal early.
        min_radius: Optional insertion-radius lower threshold stopping traversal early.

    Returns:
        [GreedyPermutation][spatial_trees.types.GreedyPermutation] holding ``order``,
        ``predecessors``, and ``radii``.
    """
    pts = as_points(points, name="points")
    metric_name, order = normalize_cover_metric(metric, p=p)
    approx_f = _validate_build_opts(method, approx)
    if pts.shape[0] > 0:
        ensure(0 <= start < pts.shape[0], f"start index {start} out of range")
    if max_points is not None:
        ensure(max_points >= 0, f"max_points must be non-negative, got {max_points}")
    min_rad = None if min_radius is None else validate_radius(min_radius, name="min_radius")
    perm_order, preds, radii = py_greedy_permutation(
        pts,
        metric=metric_name,
        p=order,
        start=start,
        method=method,
        approx=approx_f,
        max_points=max_points,
        min_radius=min_rad,
    )
    return GreedyPermutation(order=perm_order, predecessors=preds, radii=radii)
