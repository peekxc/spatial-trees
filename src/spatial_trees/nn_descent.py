"""Contains NN-Descent approximate nearest-neighbor graphs and RP-tree beam search."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._core import NNDescent as _CoreNNDescent
from .metrics import MetricSpec, normalize_cover_metric
from .types import (
    KnnResult,
    NNDescentStats,
    NNDescentStructure,
    RadiusGraph,
    as_points,
)
from .utility import ensure, infer_condensed_size


def _validate_nn_params(
    *,
    n_neighbors: int,
    delta: float,
    pruning_degree_multiplier: float,
    diversify_prob: float,
    seed: int,
) -> None:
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
        _validate_nn_params(
            n_neighbors=n_neighbors,
            delta=delta,
            pruning_degree_multiplier=pruning_degree_multiplier,
            diversify_prob=diversify_prob,
            seed=seed,
        )
        pts = as_points(points, name="points")
        canonical, order = normalize_cover_metric(metric, p=p)
        self._core = _CoreNNDescent(
            pts,
            n_neighbors=n_neighbors,
            metric=canonical,
            p=order,
            n_trees=n_trees,
            leaf_size=leaf_size,
            max_candidates=max_candidates,
            max_iters=max_iters,
            delta=delta,
            pruning_degree_multiplier=pruning_degree_multiplier,
            diversify_prob=diversify_prob,
            seed=seed,
        )

    @classmethod
    def _from_core(cls, core: _CoreNNDescent) -> NNDescent:
        obj = cls.__new__(cls)
        obj._core = core
        return obj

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
        _validate_nn_params(
            n_neighbors=n_neighbors,
            delta=delta,
            pruning_degree_multiplier=pruning_degree_multiplier,
            diversify_prob=diversify_prob,
            seed=seed,
        )
        arr = np.ascontiguousarray(np.asarray(distances, dtype=np.float64))
        finite_ok = bool(np.all(np.isfinite(arr)) and np.all(arr >= 0.0))
        ensure(finite_ok, "precomputed distances must be finite and non-negative")
        if arr.ndim == 2:
            ensure(arr.shape[0] == arr.shape[1], f"distance matrix must be square, got {arr.shape}")
            core = _CoreNNDescent.from_precomputed_square(
                arr,
                n_neighbors=n_neighbors,
                max_candidates=max_candidates,
                max_iters=max_iters,
                delta=delta,
                pruning_degree_multiplier=pruning_degree_multiplier,
                diversify_prob=diversify_prob,
                seed=seed,
            )
            return cls._from_core(core)

        ensure(arr.ndim == 1, f"precomputed distances must be 1D or 2D, got {arr.ndim}D")
        n = infer_condensed_size(int(arr.shape[0])) if n_points is None else n_points
        ensure(n >= 0, f"n_points must be non-negative, got {n}")
        core = _CoreNNDescent.from_precomputed_condensed(
            n,
            arr,
            n_neighbors=n_neighbors,
            max_candidates=max_candidates,
            max_iters=max_iters,
            delta=delta,
            pruning_degree_multiplier=pruning_degree_multiplier,
            diversify_prob=diversify_prob,
            seed=seed,
        )
        return cls._from_core(core)

    def __len__(self) -> int:
        return self._core.n_points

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
        indices, distances = self._core.neighbor_graph()
        return KnnResult(indices=indices, distances=distances)

    def search_graph(self) -> RadiusGraph:
        """Return the diversified, reverse-augmented directed search graph in CSR format.

        Returns:
            [RadiusGraph][spatial_trees.types.RadiusGraph] storing CSR topology.
        """
        indptr, indices, data = self._core.search_graph()
        return RadiusGraph(indptr=indptr, indices=indices, data=data)

    def query_knn(
        self,
        queries: ArrayLike,
        k: int = 10,
        *,
        epsilon: float = 0.1,
    ) -> KnnResult:
        """Answer approximate $k$-NN queries via greedy beam search.

        Args:
            queries: ``(m, d)`` numeric query coordinates (or 1D ``(d,)`` single query).
            k: Number of nearest neighbors requested per query.
            epsilon: Non-negative beam expansion tolerance; larger values widen the search
                frontier for higher recall.

        Returns:
            [KnnResult][spatial_trees.types.KnnResult] of shape ``(m, min(k, n))``.
        """
        ensure(k >= 0, f"k must be non-negative, got {k}")
        eps_ok = bool(np.isfinite(epsilon) and epsilon >= 0.0)
        ensure(eps_ok, f"epsilon must be finite >= 0, got {epsilon}")
        q_arr = np.asarray(queries, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)
        q_pts = as_points(q_arr, name="queries")
        ensure(
            q_pts.shape[1] == self.dim,
            f"queries dimension {q_pts.shape[1]} does not match index dimension {self.dim}",
        )
        indices, distances = self._core.query_knn(q_pts, k, epsilon)
        return KnnResult(indices=indices, distances=distances)

    def structure(self) -> NNDescentStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        (
            n_points,
            dim,
            k,
            metric,
            nbr_idx,
            nbr_dist,
            search_deg,
            raw_stats,
            pts_2d,
        ) = self._core.structure()
        return NNDescentStructure(
            n_points=n_points,
            dim=dim,
            k=k,
            metric=metric,
            neighbor_indices=nbr_idx,
            neighbor_distances=nbr_dist,
            search_degrees=search_deg,
            stats=NNDescentStats(*raw_stats),
            points=pts_2d,
        )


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
