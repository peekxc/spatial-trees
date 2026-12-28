"""Recall, search-graph, metric-generality, and degeneracy tests for NN-Descent."""

from __future__ import annotations

import numpy as np
import pytest

from spatial_trees import (
    CoverTree,
    KdTree,
    Minkowski,
    NNDescent,
    nn_descent,
    to_svg,
)


def _knn_recall(exact_idx: np.ndarray, approx_idx: np.ndarray) -> float:
    n, k = exact_idx.shape
    hits = 0
    for i in range(n):
        exact_set = set(exact_idx[i].tolist())
        hits += sum(1 for v in approx_idx[i].tolist() if v in exact_set)
    return hits / max(n * k, 1)


def test_nn_descent_graph_and_query_recall_across_dims_and_metrics() -> None:
    rng = np.random.default_rng(17)

    # Low-D and moderate-D Euclidean + L_p metrics.
    cases = ((2, "euclidean"), (16, "euclidean"), (12, "manhattan"), (8, Minkowski(3.0)))
    for dim, metric in cases:
        pts = rng.normal(size=(260, dim))
        queries = rng.normal(size=(60, dim))

        exact_tree = KdTree(pts, metric=metric, leaf_size=12)
        exact_self = exact_tree.query_knn(pts, k=11)
        exact_graph_idx = exact_self.indices[:, 1:]  # exclude self
        exact_q = exact_tree.query_knn(queries, k=10)

        index = NNDescent(pts, n_neighbors=12, metric=metric, seed=42)
        graph = index.neighbor_graph()
        assert graph.indices.shape == (260, 12)
        assert graph.distances.shape == (260, 12)
        assert not bool(np.any(graph.indices == np.arange(260)[:, None]))
        # Rows must be sorted by non-decreasing distance.
        assert bool(np.all(np.diff(graph.distances, axis=1) >= -1e-12))

        g_recall = _knn_recall(exact_graph_idx, graph.indices[:, :10])
        assert g_recall >= 0.96, f"graph recall {g_recall:.3f} < 0.96 for dim={dim}, {metric}"

        q_res = index.query_knn(queries, k=10, epsilon=0.25)
        assert q_res.indices.shape == (60, 10)
        q_recall = _knn_recall(exact_q.indices, q_res.indices)
        assert q_recall >= 0.95, f"query recall {q_recall:.3f} < 0.95 for dim={dim}, {metric}"

        # Functional entry point matches index.neighbor_graph() deterministically.
        direct = nn_descent(pts, k=12, metric=metric, seed=42)
        assert np.array_equal(direct.indices, graph.indices)
        assert np.allclose(direct.distances, graph.distances, atol=1e-12)

    # Non-Lp metrics: cosine and hellinger compared against CoverTree exact oracle.
    for metric in ("cosine", "hellinger"):
        raw = rng.uniform(0.1, 2.0, size=(200, 16))
        if metric == "hellinger":
            raw = raw / raw.sum(axis=1, keepdims=True)
        q_raw = rng.uniform(0.1, 2.0, size=(40, 16))
        if metric == "hellinger":
            q_raw = q_raw / q_raw.sum(axis=1, keepdims=True)

        oracle = CoverTree(raw, metric=metric)
        exp_self = oracle.query_knn(raw, k=11).indices[:, 1:]
        exp_q = oracle.query_knn(q_raw, k=8).indices

        idx = NNDescent(raw, n_neighbors=12, metric=metric, seed=19)
        assert _knn_recall(exp_self, idx.neighbor_graph().indices[:, :10]) >= 0.94
        assert _knn_recall(exp_q, idx.query_knn(q_raw, k=8, epsilon=0.25).indices) >= 0.93


def test_nn_descent_precomputed_search_graph_and_display() -> None:
    rng = np.random.default_rng(31)
    pts = rng.normal(size=(90, 3))
    diff = pts[:, None, :] - pts[None, :, :]
    sq = np.linalg.norm(diff, axis=2)
    iu, iv = np.triu_indices(90, k=1)
    cond = sq[iu, iv]

    idx_sq = NNDescent.from_precomputed(sq, n_neighbors=10, seed=5)
    idx_cond = NNDescent.from_precomputed(cond, n_neighbors=10, seed=5)
    assert idx_sq.dim == 0
    assert idx_sq.metric == "precomputed"
    assert np.array_equal(idx_sq.neighbor_graph().indices, idx_cond.neighbor_graph().indices)

    # Exact non-self 10-NN oracle.
    order = np.argsort(sq, axis=1, kind="stable")[:, 1:11]
    assert _knn_recall(order, idx_sq.neighbor_graph().indices) >= 0.97

    # Search graph CSR structure and stats.
    sg = idx_sq.search_graph()
    assert sg.num_rows == 90
    assert sg.nnz == idx_sq.stats.search_graph_edges
    assert idx_sq.stats.iterations >= 1
    assert idx_sq.stats.distance_evals > 0

    with pytest.raises(ValueError):
        idx_sq.query_knn(pts[:5], k=5)

    # Planar SVG rendering works for 2D and higher-D NNDescent indexes.
    idx_2d = NNDescent(rng.normal(size=(60, 2)), n_neighbors=8, seed=9)
    svg_2d = to_svg(idx_2d, width=640, height=280)
    assert "<svg" in svg_2d and "NNDescent" in svg_2d
    svg_hd = to_svg(idx_sq, width=640, height=280)
    assert "<svg" in svg_hd


def test_nn_descent_degenerate_inputs_and_validation() -> None:
    empty = NNDescent(np.zeros((0, 3)), n_neighbors=5)
    assert len(empty) == 0 and empty.n_neighbors == 0
    assert empty.neighbor_graph().indices.shape == (0, 0)
    assert empty.query_knn(np.zeros((4, 3)), k=3).indices.shape == (4, 0)

    single = NNDescent(np.array([[1.0, 2.0]]), n_neighbors=5)
    assert len(single) == 1 and single.n_neighbors == 0
    assert single.neighbor_graph().indices.shape == (1, 0)
    q1 = single.query_knn([1.0, 2.0], k=3)
    assert q1.indices.shape == (1, 1) and int(q1.indices[0, 0]) == 0

    # Small n <= k + 1 gives 100% exact non-self neighbors.
    small = np.array([[0, 0], [1, 0], [4, 0], [10, 0]], dtype=np.int64)
    idx_s = NNDescent(small, n_neighbors=10)
    assert idx_s.n_neighbors == 3
    assert idx_s.neighbor_graph().indices[0].tolist() == [1, 2, 3]

    # Duplicate/coincident points handled without self-loops or NaN.
    dups = np.full((25, 4), 3.0)
    idx_d = NNDescent(dups, n_neighbors=6)
    g_d = idx_d.neighbor_graph()
    assert g_d.indices.shape == (25, 6)
    assert np.allclose(g_d.distances, 0.0)
    assert not bool(np.any(g_d.indices == np.arange(25)[:, None]))

    # Validation errors.
    pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    for bad_call in (
        lambda: NNDescent(pts, n_neighbors=0),
        lambda: NNDescent(pts, delta=-0.1),
        lambda: NNDescent(pts, delta=1.5),
        lambda: NNDescent(pts, pruning_degree_multiplier=0.0),
        lambda: NNDescent(pts, diversify_prob=2.0),
        lambda: NNDescent(pts).query_knn(pts, k=2, epsilon=-0.1),
        lambda: NNDescent(pts).query_knn(np.zeros((2, 3)), k=2),
    ):
        with pytest.raises(ValueError):
            bad_call()
