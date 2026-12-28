"""Contains the Simplified Nearest-Ancestor Cover Tree for general metric spaces."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _CoverTree
from .metrics import MetricSpec, normalize_cover_metric, parse_metric_name
from .types import (
    CoverTreeStructure,
    Indices,
    KnnResult,
    LayoutName,
    Points,
    RadiusGraph,
    as_indices,
    as_point_batch,
    as_points,
    as_precomputed_distances,
    knn_search,
    radius_search,
    validate_choice,
)
from .utility import ensure, validate_radius


def _validate_base(base: float) -> float:
    b = float(base)
    valid = math.isfinite(b) and b > 1.0
    ensure(valid, f"base must be finite and strictly greater than 1.0, got {base}")
    return b


class CoverTree:
    """Simplified nearest-ancestor cover tree for arbitrary metric spaces.

    This class indexes points in any metric space satisfying the triangle inequality—
    including Euclidean, $L_p$, angular/cosine, and precomputed finite distance spaces—
    with dynamic point insertion and removal alongside flat arena compaction for
    dual-tree queries and spanning trees.

    Args:
        points: ``(n, d)`` numeric point coordinates.
        metric: Metric name or [Minkowski][spatial_trees.metrics.Minkowski] descriptor.
        p: Optional Minkowski exponent when ``metric="minkowski"``.
        base: Geometric scale base $b > 1$ (default ``1.3``).

    See Also:
        [CoverTree.from_precomputed][spatial_trees.covertree.CoverTree.from_precomputed],
        [KdTree][spatial_trees.kdtree.KdTree], [mst][spatial_trees.mst.mst]

    References:
        - Izbicki, M., & Shelton, C. R. (2015). *Faster cover trees*. ICML, 1162–1170.
        - Beygelzimer, A., Kakade, S., & Langford, J. (2006). *Cover trees for nearest
          neighbor*. ICML, 97–104.

    ??? question "Structural invariants"
        Every logical node $p$ at integer scale $i$ with base $b > 1$ satisfies
        covering ($d(p, c) \\le b^i$ for every child $c$), sibling separation
        ($d(c_1, c_2) > b^j$ for distinct children at scale $j$), and the
        nearest-ancestor invariant (every descendant $q$ of $c$ is at least as close
        to $c$ as to any sibling of $c$ at the same scale), while caching the exact
        furthest descendant distance for triangle-inequality pruning.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        base: float = 1.3,
        layout: LayoutName = "dfs",
    ) -> None:
        pts = as_points(points, name="points")
        metric_name, order = normalize_cover_metric(metric, p=p)
        b = _validate_base(base)
        validate_choice(layout, LayoutName, "layout")
        self._core = _CoverTree(pts, metric=metric_name, p=order, base=b)
        if layout != "dfs":
            self._core.compact(layout)

    @classmethod
    def from_precomputed(
        cls,
        distances: ArrayLike,
        *,
        n_points: int | None = None,
        base: float = 1.3,
        layout: LayoutName = "dfs",
    ) -> CoverTree:
        """Construct a cover tree over an arbitrary finite metric space.

        This factory accepts either a square symmetric distance matrix or a condensed
        upper-triangular distance vector of length $n(n - 1)/2$.

        Args:
            distances: ``(n, n)`` square distance matrix or ``(n*(n-1)/2,)`` condensed vector.
            n_points: Optional vertex count required only to disambiguate ``n=0`` vs ``n=1``
                for an empty condensed vector.
            base: Geometric scale base $b > 1$ (default ``1.3``).
            layout: Contiguous arena layout (``"dfs"``, ``"bfs"``, or ``"veb"``).

        Returns:
            Constructed [CoverTree][spatial_trees.covertree.CoverTree] over the finite space.
        """
        b = _validate_base(base)
        validate_choice(layout, LayoutName, "layout")
        arr, n = as_precomputed_distances(distances, n_points=n_points)
        inst = cls.__new__(cls)
        inst._core = (
            _CoverTree.from_square(arr, base=b)
            if n is None
            else _CoverTree.from_condensed(n, arr, base=b)
        )
        if layout != "dfs":
            inst._core.compact(layout)
        return inst

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this cover tree."""
        return (
            f"CoverTree(n_points={self.n_points}, dim={self.dim}, "
            f"metric={self.metric!r}, base={self.base}, n_nodes={self.n_nodes}, "
            f"layout={self.layout!r})"
        )

    def __getstate__(self) -> tuple[str, object, int, str, float, str]:
        condensed = self._core.condensed_distances()
        if condensed is not None:
            return ("precomputed", condensed, self.n_points, self.metric, self.base, self.layout)
        return ("coords", self.points, self.n_points, self.metric, self.base, self.layout)

    def __setstate__(self, state: tuple[str, object, int, str, float, str]) -> None:
        kind, payload, n_points, metric_str, base, layout = state
        if kind == "precomputed":
            self._core = _CoverTree.from_condensed(
                n_points, np.asarray(payload, dtype=np.float64), base=base
            )
        else:
            metric_name, order = parse_metric_name(metric_str)
            self._core = _CoverTree(
                np.asarray(payload, dtype=np.float64), metric=metric_name, p=order, base=base
            )
        if layout != "dfs":
            self._core.compact(layout)

    @property
    def layout(self) -> str:
        """Return the active arena memory layout (``"dfs"``, ``"bfs"``, or ``"veb"``)."""
        return self._core.layout

    @property
    def n_points(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the ambient coordinate dimensionality (``0`` for precomputed spaces)."""
        return self._core.dim

    @property
    def n_nodes(self) -> int:
        """Return the number of logical cover nodes."""
        return self._core.n_nodes

    @property
    def n_arena_nodes(self) -> int:
        """Return the number of compacted arena nodes exposed to dual-tree traversals."""
        return self._core.n_arena_nodes

    @property
    def base(self) -> float:
        """Return the geometric scale base $b > 1$."""
        return self._core.base

    @property
    def metric(self) -> str:
        """Return the canonical metric identifier."""
        return self._core.metric

    @property
    def height(self) -> int:
        """Return the maximum depth of the logical cover hierarchy."""
        return self._core.height

    @property
    def root_radius(self) -> float:
        """Return the cached maximum distance from the root representative to any point."""
        return self._core.root_radius

    @property
    def level_range(self) -> tuple[int, int] | None:
        """Return ``(min_level, max_level)`` across logical cover nodes, or ``None`` if empty."""
        return self._core.level_range

    @property
    def level_counts(self) -> dict[int, int]:
        """Return a sorted mapping ``{level: node_count}`` across active scale levels."""
        return dict(self._core.level_counts())

    @property
    def points(self) -> Points:
        """Return a copy of the stored ``(n, d)`` coordinates (empty for precomputed spaces)."""
        return self._core.points()

    def net_at_level(self, level: int) -> Indices:
        """Return sorted point indices forming the cover set $C_{\\text{level}}$.

        This method returns the root representative together with every logical node at
        scale $\\ge \\text{level}$, giving a monotone hierarchy of multi-scale covers.

        Args:
            level: Integer scale threshold.

        Returns:
            Sorted 1D ``int64`` array of representative point indices.
        """
        return self._core.net_at_level(level)

    def net_at_radius(self, radius: float) -> Indices:
        """Return sorted point indices forming an exact covering net at ``radius``.

        Every indexed point lies within exact metric distance $\\le \\text{radius}$ of at
        least one returned representative, using each node's cached exact ``max_dist``.

        Args:
            radius: Non-negative covering radius.

        Returns:
            Sorted 1D ``int64`` array of representative point indices.
        """
        return self._core.net_at_radius(validate_radius(radius))

    def insert(self, points: ArrayLike) -> int | Indices:
        """Insert one coordinate point ``(d,)`` or a batch ``(m, d)`` in place.

        This method appends coordinate vectors while preserving all four cover-tree
        invariants, compacting the internal arena once per call.

        Args:
            points: Single ``(d,)`` coordinate vector or ``(m, d)`` coordinate matrix.

        Returns:
            Zero-based integer index for a single point, or ``(m,)`` ``int64`` array of
            assigned point indices for a 2D batch.

        !!! warning
            This method mutates the tree in place and is only supported for coordinate-backed
            cover trees (not precomputed distance matrices).
        """
        ensure(self.metric != "precomputed", "insert is not supported for precomputed cover trees")
        pts, single = as_point_batch(points, dim=self.dim)
        ids = self._core.insert(pts)
        return int(ids[0]) if single else ids

    def remove(self, indices: int | ArrayLike) -> None:
        """Remove one point index or a 1D batch of unique point indices in place.

        This method detaches removed points, reinserts orphaned descendants while
        preserving cover-tree invariants, and compacts the arena once so surviving
        indices remain dense in ``0..len(tree)`` (matching ``np.delete``).

        Args:
            indices: Single zero-based point index or 1D array-like of unique indices.

        !!! warning
            This method mutates the tree in place and shifts surviving point indices to
            remain dense in ``0..len(tree)``.
        """
        ensure(self.metric != "precomputed", "remove is not supported for precomputed cover trees")
        self._core.remove(as_indices(np.atleast_1d(indices), name="indices"))

    def compact(self, layout: LayoutName = "veb") -> CoverTree:
        """Rebuild the flat contiguous dual-tree arena in ``layout`` order.

        Args:
            layout: Target contiguous arena ordering (``"dfs"``, ``"bfs"``, or ``"veb"``).

        Returns:
            This cover tree instance for chaining.
        """
        validate_choice(layout, LayoutName, "layout")
        self._core.compact(layout)
        return self

    def verify_invariants(self) -> None:
        """Verify nesting, covering, sibling separation, nearest-ancestor, and ``max_dist`` bounds.

        This diagnostic method raises ``ValueError`` if any cover-tree structural invariant
        is violated.
        """
        self._core.verify_invariants()

    def query_knn(self, queries: ArrayLike, k: int = 1, *, eps: float = 0.0) -> KnnResult:
        """Find exact or $(1 + \\varepsilon)$-approximate $k$ nearest reference points per query.

        This method traverses the cover tree with best-first triangle-inequality pruning,
        clamping returned columns to ``min(k, n_points)``.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            k: Requested number of nearest neighbors per query (non-negative integer).
            eps: Non-negative relative approximation factor (``0.0`` guarantees exact output).

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] holding ``(m, k_eff)`` indices and distances.
        """
        ensure(self.metric != "precomputed", "use dual_knn for precomputed cover trees")
        return knn_search(self._core.query_knn, queries, k, self.dim, eps)

    def count_radius(self, queries: ArrayLike, radius: float) -> Indices:
        """Count reference points within closed metric radius ``radius`` of each query.

        This method uses whole-subtree acceptance to count enclosed balls in $O(1)$ time
        without materializing CSR neighbor arrays.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            ``(m,)`` ``int64`` array of neighbor counts per query row.
        """
        ensure(self.metric != "precomputed", "count_radius is unsupported for precomputed trees")
        return radius_search(self._core.count_radius, queries, radius, self.dim)

    def query_radius(self, queries: ArrayLike, radius: float) -> RadiusGraph:
        """Find all reference points within a closed metric ball around each query.

        This method returns every point $x$ satisfying $d(q, x) \\le r$ for each query row
        $q$, sorted by ascending distance within each compressed sparse row.

        Args:
            queries: ``(m, d)`` query coordinates matching the tree's dimensionality.
            radius: Non-negative closed search radius (may be ``math.inf``).

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR neighbors and distances.
        """
        ensure(self.metric != "precomputed", "use dual_radius_graph for precomputed cover trees")
        return RadiusGraph(*radius_search(self._core.query_radius, queries, radius, self.dim))

    def structure(self) -> CoverTreeStructure:
        """Export a read-only structural snapshot of the logical cover hierarchy.

        This method returns flat NumPy arrays describing representative point indices,
        parent links, scale levels, cached descendant radii, and coordinates.

        Returns:
            [CoverTreeStructure][spatial_trees.types.CoverTreeStructure] snapshot of the tree.
        """
        meta, arrays = self._core.structure()
        return CoverTreeStructure(*meta, *arrays)
