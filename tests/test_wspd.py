"""Invariant, oracle, and approximation-guarantee tests for `Wspd` and derived solvers."""

from __future__ import annotations

import heapq

import numpy as np
import pytest

from spatial_trees import (
    CoverTree,
    GreedyTree,
    SplitTree,
    Wspd,
    approx_diameter,
    approx_mst,
    closest_pair,
    k_closest_pairs,
    prim_mst,
    t_spanner,
    to_svg,
)


def _all_pairs_dijkstra(n: int, edges: np.ndarray, weights: np.ndarray) -> np.ndarray:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (u, v), w in zip(edges.tolist(), weights.tolist(), strict=True):
        adj[u].append((v, w))
        adj[v].append((u, w))
    dist_mat = np.full((n, n), np.inf, dtype=np.float64)
    for src in range(n):
        dist = np.full(n, np.inf, dtype=np.float64)
        used = np.zeros(n, dtype=bool)
        dist[src] = 0.0
        for _ in range(n):
            masked = np.where(used, np.inf, dist)
            u = int(np.argmin(masked))
            if not np.isfinite(masked[u]):
                break
            used[u] = True
            for v, w in adj[u]:
                cand = dist[u] + w
                if cand < dist[v]:
                    dist[v] = cand
        dist_mat[src] = dist
    return dist_mat


def _oracle_greedy_spanner(dmat: np.ndarray, t: float) -> np.ndarray:
    """Exact O(n^2) textbook greedy t-spanner oracle using Dijkstra."""
    n = int(dmat.shape[0])
    iu, iv = np.triu_indices(n, k=1)
    dists = dmat[iu, iv]
    order = np.lexsort((iv, iu, dists))
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    edges: list[tuple[int, int]] = []
    for idx in order.tolist():
        u = int(iu[idx])
        v = int(iv[idx])
        d = float(dists[idx])
        limit = t * d
        dist = [float("inf")] * n
        dist[u] = 0.0
        pq: list[tuple[float, int]] = [(0.0, u)]
        covered = False
        while pq:
            du, x = heapq.heappop(pq)
            if du > limit + 1e-12:
                break
            if du > dist[x]:
                continue
            if x == v:
                covered = True
                break
            for y, w in adj[x]:
                nd = du + w
                if nd <= limit + 1e-12 and nd < dist[y]:
                    dist[y] = nd
                    heapq.heappush(pq, (nd, y))
        if not covered:
            adj[u].append((v, d))
            adj[v].append((u, d))
            edges.append((u, v))
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def test_wspd_invariants_and_all_algorithms_match_oracles() -> None:
    rng = np.random.default_rng(202)
    pts = rng.uniform(-10.0, 10.0, size=(65, 2))
    n = pts.shape[0]

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    iu, iv = np.triu_indices(n, k=1)
    pair_d = dmat[iu, iv]
    order = np.lexsort((iv, iu, pair_d))
    true_pairs = np.column_stack((iu[order], iv[order]))
    true_dists = pair_d[order]
    true_diam = float(true_dists[-1])
    true_mst = prim_mst(pts).total_weight

    st = SplitTree(pts)
    w = Wspd(st, s=2.5)
    w.verify_invariants()
    assert len(w) == w.n_pairs and w.n_points == n and w.s == 2.5
    assert "Wspd(" in repr(w)
    assert w.pairs.shape == (w.n_pairs, 2)
    rep_e, rep_w = w.representative_edges()
    assert rep_e.shape == (w.n_pairs, 2) and rep_w.shape == (w.n_pairs,)
    a_ids, b_ids = w.pair_points(0)
    assert a_ids.size >= 1 and b_ids.size >= 1
    assert "<svg" in to_svg(w)

    # 1. Exact closest pair & k-closest pairs (via Wspd and top-level helpers).
    cp = closest_pair(pts)
    assert cp is not None
    assert (cp[0], cp[1]) == (int(true_pairs[0, 0]), int(true_pairs[0, 1]))
    assert cp[2] == pytest.approx(float(true_dists[0]), abs=1e-12)

    for k in (1, 10, 40):
        res_k = k_closest_pairs(w, k)
        assert np.array_equal(res_k.pairs, true_pairs[:k])
        assert np.allclose(res_k.distances, true_dists[:k], atol=1e-12)

    # 2. Geometric t-spanner verified against all-pairs shortest paths across all 3 methods.
    for method in ("greedy", "pruned", "wspd"):
        for stretch_t in (1.5, 2.0, 3.0):
            sp = t_spanner(st, t=stretch_t, method=method)
            assert sp.stretch <= stretch_t + 1e-12
            g_dist = _all_pairs_dijkstra(n, sp.edges, sp.weights)
            ratios = g_dist[iu, iv] / np.maximum(dmat[iu, iv], 1e-15)
            assert float(np.max(ratios)) <= stretch_t + 1e-10
            if method == "greedy":
                oracle_e = _oracle_greedy_spanner(dmat, stretch_t)
                assert np.array_equal(sp.edges, oracle_e)

    # Prebuilt Wspd spanner dispatch: greedy works for any s > 0, pruned needs t1 < t.
    sp_from_w = w.spanner(method="greedy", t=2.0)
    assert np.array_equal(sp_from_w.edges, t_spanner(st, t=2.0, method="greedy").edges)
    w_dense = Wspd(st, s=24.0)
    sp_pruned_w = w_dense.spanner(method="pruned", t=2.0)
    assert sp_pruned_w.edges.shape[0] < w_dense.spanner().edges.shape[0]

    # 3. (1 - eps)-approximate diameter with certified upper bound.
    for eps in (0.2, 0.05):
        diam = approx_diameter(st, eps=eps)
        assert diam.distance >= (1.0 - eps) * true_diam - 1e-11
        assert diam.distance <= true_diam + 1e-11
        assert diam.upper_bound >= true_diam - 1e-11

    # 4. Exact & (1 + 2/s)-approximate all-nearest neighbors.
    d_no_self = dmat.copy()
    np.fill_diagonal(d_no_self, np.inf)
    exp_nn_id = np.argmin(d_no_self, axis=1)
    exp_nn_d = d_no_self[np.arange(n), exp_nn_id]

    exact_ann = w.all_nearest_neighbors(approx=False)
    approx_ann = w.all_nearest_neighbors(approx=True)
    assert np.array_equal(exact_ann.indices[:, 0], exp_nn_id)
    assert np.allclose(exact_ann.distances[:, 0], exp_nn_d, atol=1e-11)
    assert bool(np.all(approx_ann.distances[:, 0] <= (1.0 + 2.0 / 2.5) * exp_nn_d + 1e-11))

    # 5. (1 + eps)-approximate MST and exact BCP MST.
    for eps in (0.5, 0.15):
        a_mst = approx_mst(st, eps=eps)
        assert a_mst.edges.shape == (n - 1, 2)
        assert a_mst.total_weight >= true_mst - 1e-10
        assert a_mst.total_weight <= (1.0 + eps) * true_mst + 1e-10

    bcp_mst = w.mst(method="bcp")
    assert bcp_mst.edges.shape == (n - 1, 2)
    assert bcp_mst.total_weight == pytest.approx(true_mst, abs=1e-10)


def test_wspd_metric_trees_duplicates_and_validation() -> None:
    rng = np.random.default_rng(303)
    geo = np.column_stack([rng.uniform(-1.3, 1.3, 45), rng.uniform(-2.8, 2.8, 45)])
    geo_mst = prim_mst(geo, metric="haversine").total_weight

    for tree_obj in (
        GreedyTree(geo, metric="haversine"),
        CoverTree(geo, metric="haversine", base=1.5),
    ):
        w_m = Wspd(tree_obj, s=2.5)
        w_m.verify_invariants()
        res_bcp = w_m.mst(method="bcp")
        assert res_bcp.total_weight == pytest.approx(geo_mst, abs=1e-9)
        res_app = w_m.mst(method="approx")
        assert res_app.total_weight <= (1.0 + 4.0 / 2.5) * geo_mst + 1e-9
        # Verify exact greedy and pruned spanners on non-Euclidean haversine metric trees.
        for meth in ("greedy", "pruned", "wspd"):
            sp_geo = t_spanner(tree_obj, t=2.0, method=meth)
            assert sp_geo.stretch <= 2.0 + 1e-12
            assert sp_geo.edges.shape[0] >= geo.shape[0] - 1

    # Sparsity verification on 2D point cloud (n = 250, t = 2.0).
    pts_250 = rng.uniform(0.0, 1.0, size=(250, 2))
    st_250 = SplitTree(pts_250)
    sp_g = t_spanner(st_250, t=2.0, method="greedy")
    sp_p = t_spanner(st_250, t=2.0, method="pruned")
    sp_w = t_spanner(st_250, t=2.0, method="wspd")
    assert sp_g.edges.shape[0] < 2.5 * 250
    assert sp_p.edges.shape[0] < 3.5 * 250
    assert sp_g.edges.shape[0] * 10 < sp_w.edges.shape[0]
    # Center-representative trees (GreedyTree, CoverTree) match exact greedy oracle too.
    dmat_small = np.linalg.norm(pts_250[:50, None, :] - pts_250[None, :50, :], axis=2)
    oracle_50 = _oracle_greedy_spanner(dmat_small, 2.0)
    for tree_kind in ("splittree", "greedytree", "covertree"):
        sp_k = t_spanner(pts_250[:50], t=2.0, method="greedy", tree=tree_kind)
        assert np.array_equal(sp_k.edges, oracle_50)

    # Coincident duplicates & tiny inputs.
    pts_dup = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, 4.0], [3.0, 4.0]])
    w_dup = Wspd(pts_dup, s=2.5)
    w_dup.verify_invariants()
    cp = w_dup.closest_pair()
    assert cp == (0, 1, 0.0)
    kcp = w_dup.k_closest_pairs(4)
    assert np.allclose(kcp.distances[:2], 0.0)
    assert np.allclose(kcp.distances[2:], 5.0)
    assert w_dup.mst(method="bcp").total_weight == pytest.approx(5.0, abs=1e-12)
    for meth in ("greedy", "pruned", "wspd"):
        sp_dup = t_spanner(pts_dup, t=2.0, method=meth)
        assert sp_dup.edges.shape[0] >= 3
        assert t_spanner(np.zeros((0, 2)), t=2.0, method=meth).edges.shape == (0, 2)
        assert t_spanner(np.array([[1.0, 2.0]]), t=2.0, method=meth).edges.shape == (0, 2)

    assert closest_pair(np.array([[1.0, 2.0]])) is None
    assert Wspd(np.zeros((0, 2)), s=2.5).diameter().distance == 0.0

    # Validation errors.
    w_small_s = Wspd(pts_dup, s=1.5)
    invalid = (
        lambda: Wspd(pts_dup, s=0.0),
        lambda: w_small_s.closest_pair(),
        lambda: w_small_s.mst(method="approx"),
        lambda: w_small_s.all_nearest_neighbors(),
        lambda: t_spanner(pts_dup, t=1.0),
        lambda: t_spanner(pts_dup, t=2.0, method="invalid"),  # pyrefly: ignore[bad-argument-type]
        lambda: w_small_s.spanner(method="greedy"),
        lambda: w_small_s.spanner(method="pruned", t=2.0),
        lambda: w_small_s.spanner(method="wspd", t=2.0),
        lambda: approx_diameter(pts_dup, eps=1.0),
        lambda: approx_mst(pts_dup, eps=0.0),
    )
    for fn in invalid:
        with pytest.raises(ValueError):
            fn()
