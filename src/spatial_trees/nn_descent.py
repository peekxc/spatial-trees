"""Contains NN-Descent approximate nearest-neighbor graphs and RP-tree beam search."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._core import NNDescent as _CoreNNDescent
from .metrics import MetricSpec, normalize_cover_metric, parse_metric_name
from .types import (
    KnnResult,
    NNDescentStats,
    NNDescentStructure,
    RadiusGraph,
    as_point_batch,
    as_points,
    as_precomputed_distances,
    knn_search,
)
from .utility import ensure, validate_nonneg_finite

type _NNConfig = tuple[
    int, int | None, int | None, int | None, int | None, float, float, float, int
]


def _nn_config(
    n_neighbors: int,
    n_trees: int | None,
    leaf_size: int | None,
    max_candidates: int | None,
    max_iters: int | None,
    delta: float,
    pruning_degree_multiplier: float,
    diversify_prob: float,
    seed: int,
) -> _NNConfig:
    ensure(n_neighbors >= 1, f"n_neighbors must be at least 1, got {n_neighbors}")
    ensure(0.0 <= delta <= 1.0, f"delta must lie in [0, 1], got {delta}")
    ensure(
        pruning_degree_multiplier > 0.0,
        f"pruning_degree_multiplier must be positive, got {pruning_degree_multiplier}",
    )
    ensure(
        0.0 <= diversify_prob <= 1.0,
        f"diversify_prob must lie in [0, 1], got {diversify_prob}",
    )
    ensure(seed >= 0, f"seed must be non-negative, got {seed}")
    return (
        n_neighbors,
        n_trees,
        leaf_size,
        max_candidates,
        max_iters,
        delta,
        pruning_degree_multiplier,
        diversify_prob,
        seed,
    )


class NNDescent:
    """Approximate nearest-neighbor graph and query index built via NN-Descent.

    This class builds an approximate $k$-nearest-neighbor graph over arbitrary metric
    spaces by initializing neighbor heaps from a forest of random-projection trees and
    iteratively refining them through local neighbor-of-neighbor joins. A diversified,
    reverse-augmented search graph enables fast out-of-sample greedy beam queries.

    Args:
        points: ``(n, d)`` numeric point coordinates.
        n_neighbors: Target neighbor-graph degree $k \\ge 1$.
        metric: Metric specification (any coordinate metric supported by
            [CoverTree][spatial_trees.covertree.CoverTree]).
        p: Optional Minkowski order when ``metric="minkowski"``.
        n_trees: Number of random-projection initialization trees (``None`` = automatic).
        leaf_size: Maximum RP-tree leaf size (``None`` = automatic).
        max_candidates: Per-vertex candidate pool cap per iteration (``None`` = automatic).
        max_iters: Maximum NN-Descent local-join iterations (``None`` = automatic).
        delta: Early-stopping update-rate threshold in ``[0, 1]``.
        pruning_degree_multiplier: Search-graph degree cap multiplier relative to ``n_neighbors``.
        diversify_prob: Probability in ``[0, 1]`` of applying RNG edge pruning.
        seed: Deterministic random seed.

    See Also:
        [nn_descent][spatial_trees.nn_descent.nn_descent],
        [KdTree][spatial_trees.kdtree.KdTree],
        [CoverTree][spatial_trees.covertree.CoverTree]

    References:
        - Dong, W., Moses, C., & Li, K. (2011). *Efficient k-nearest neighbor graph
          construction for generic similarity measures*. WWW, 577–586.
        - Harwood, B., & Drummond, T. (2016). *FANNG: Fast approximate nearest neighbours
          in high dimensional spaces*. CVPR, 5713–5722.
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        n_neighbors: int = 15,
        metric: MetricSpec = "euclidean",
        p: float | None = None,
        n_trees: int | None = None,
        leaf_size: int | None = None,
        max_candidates: int | None = None,
        max_iters: int | None = None,
        delta: float = 0.001,
        pruning_degree_multiplier: float = 1.5,
        diversify_prob: float = 1.0,
        seed: int = 42,
    ) -> None:
        cfg = _nn_config(
            n_neighbors,
            n_trees,
            leaf_size,
            max_candidates,
            max_iters,
            delta,
            pruning_degree_multiplier,
            diversify_prob,
            seed,
        )
        pts = as_points(points, name="points")
        canonical, order = normalize_cover_metric(metric, p=p)
        self._cfg: _NNConfig = cfg
        self._core = _CoreNNDescent(pts, cfg, metric=canonical, p=order)

    @classmethod
    def from_precomputed(
        cls,
        distances: ArrayLike,
        *,
        n_neighbors: int = 15,
        n_points: int | None = None,
        max_candidates: int | None = None,
        max_iters: int | None = None,
        delta: float = 0.001,
        pruning_degree_multiplier: float = 1.5,
        diversify_prob: float = 1.0,
        seed: int = 42,
    ) -> NNDescent:
        """Build an NN-Descent graph from a square or condensed pairwise distance array.

        Args:
            distances: Square ``(n, n)`` or condensed ``(n*(n-1)/2,)`` distance array.
            n_neighbors: Target neighbor-graph degree $k \\ge 1$.
            n_points: Optional vertex count disambiguating empty condensed vectors.
            max_candidates: Per-vertex candidate pool cap per iteration.
            max_iters: Maximum NN-Descent local-join iterations.
            delta: Early-stopping update-rate threshold in ``[0, 1]``.
            pruning_degree_multiplier: Search-graph degree cap multiplier.
            diversify_prob: Probability in ``[0, 1]`` of applying RNG edge pruning.
            seed: Deterministic random seed.

        Returns:
            Initialized [NNDescent][spatial_trees.nn_descent.NNDescent] instance.
        """
        cfg = _nn_config(
            n_neighbors,
            0,
            None,
            max_candidates,
            max_iters,
            delta,
            pruning_degree_multiplier,
            diversify_prob,
            seed,
        )
        arr, n = as_precomputed_distances(distances, n_points=n_points)
        inst = cls.__new__(cls)
        inst._cfg = cfg
        inst._core = (
            _CoreNNDescent.from_precomputed_square(arr, cfg)
            if n is None
            else _CoreNNDescent.from_precomputed_condensed(n, arr, cfg)
        )
        return inst

    def __len__(self) -> int:
        """Return the number of indexed points."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this NN-Descent index."""
        return (
            f"NNDescent(n_points={self.n_points}, dim={self.dim}, "
            f"n_neighbors={self.n_neighbors}, metric={self.metric!r})"
        )

    def __getstate__(self) -> tuple[str, object, int, str, _NNConfig]:
        condensed = self._core.condensed_distances()
        if condensed is not None:
            return ("precomputed", condensed, self.n_points, self.metric, self._cfg)
        return ("coords", self._core.points(), self.n_points, self.metric, self._cfg)

    def __setstate__(self, state: tuple[str, object, int, str, _NNConfig]) -> None:
        kind, payload, n_points, metric_str, cfg = state
        self._cfg = cfg
        if kind == "precomputed":
            self._core = _CoreNNDescent.from_precomputed_condensed(
                n_points, np.asarray(payload, dtype=np.float64), cfg
            )
            return
        metric_name, order = parse_metric_name(metric_str)
        self._core = _CoreNNDescent(
            np.asarray(payload, dtype=np.float64), cfg, metric=metric_name, p=order
        )

    @property
    def n_points(self) -> int:
        """Number of indexed points."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Ambient coordinate dimensionality (``0`` for precomputed spaces)."""
        return self._core.dim

    @property
    def n_neighbors(self) -> int:
        """Effective neighbor-graph degree $\\min(k, \\max(n - 1, 0))$."""
        return self._core.n_neighbors

    @property
    def metric(self) -> str:
        """Canonical name of the indexed metric."""
        return self._core.metric

    @property
    def stats(self) -> NNDescentStats:
        """Build-time iteration, evaluation, and search-graph diagnostics."""
        return NNDescentStats(*self._core.stats)

    def neighbor_graph(self) -> KnnResult:
        """Return the approximate non-self $k$-NN graph built over the indexed points.

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] of shape ``(n, k_eff)``.
        """
        return KnnResult(*self._core.neighbor_graph())

    def search_graph(self) -> RadiusGraph:
        """Return the diversified, reverse-augmented directed search graph in CSR format.

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR topology.
        """
        return RadiusGraph(*self._core.search_graph())

    def query_knn(
        self,
        queries: ArrayLike,
        k: int = 10,
        *,
        epsilon: float = 0.1,
        eps: float | None = None,
    ) -> KnnResult:
        """Answer approximate $k$-NN queries via greedy beam search.

        Args:
            queries: ``(m, d)`` numeric query coordinates (or 1D ``(d,)`` single query).
            k: Number of nearest neighbors requested per query.
            epsilon: Non-negative beam expansion tolerance; larger values widen the search
                frontier for higher recall.
            eps: Optional alias for ``epsilon`` matching the exact-tree ``query_knn`` API.

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] of shape ``(m, min(k, n))``.
        """
        raw_eps = epsilon if eps is None else eps
        eps_f = validate_nonneg_finite(raw_eps, "eps" if eps is not None else "epsilon")
        q_pts, _ = as_point_batch(queries, dim=self.dim, name="queries")
        return knn_search(self._core.query_knn, q_pts, k, self.dim, eps_f)

    def structure(self) -> NNDescentStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        s = self._core.structure()
        return NNDescentStructure(*s[:7], NNDescentStats(*s[7]), s[8])


def nn_descent(
    points: ArrayLike,
    *,
    k: int = 15,
    metric: MetricSpec = "euclidean",
    p: float | None = None,
    n_trees: int | None = None,
    max_candidates: int | None = None,
    max_iters: int | None = None,
    delta: float = 0.001,
    seed: int = 42,
) -> KnnResult:
    """Compute an approximate non-self $k$-nearest-neighbor graph directly via NN-Descent.

    This convenience function constructs an [NNDescent][spatial_trees.nn_descent.NNDescent]
    index and immediately returns its approximate neighbor graph.

    Args:
        points: ``(n, d)`` numeric point coordinates.
        k: Number of approximate neighbors per point ($k \\ge 1$).
        metric: Metric specification.
        p: Optional Minkowski order when ``metric="minkowski"``.
        n_trees: Optional number of RP-tree initializers.
        max_candidates: Optional per-vertex candidate pool cap.
        max_iters: Optional maximum local-join iterations.
        delta: Early-stopping update-rate threshold in ``[0, 1]``.
        seed: Deterministic random seed.

    Returns:
        [KnnResult][spatial_trees.types.KnnResult] containing ``(n, min(k, max(n - 1, 0)))``
        approximate neighbor indices and distances.
    """
    index = NNDescent(
        points,
        n_neighbors=k,
        metric=metric,
        p=p,
        n_trees=n_trees,
        max_candidates=max_candidates,
        max_iters=max_iters,
        delta=delta,
        seed=seed,
    )
    return index.neighbor_graph()
