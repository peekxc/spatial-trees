"""Invariant and brute-force oracle tests for `KdTree` and $L_p$ metrics."""

from __future__ import annotations

import gc
import itertools
import math

import numpy as np
import pytest

from spatial_trees import KdTree, Minkowski, dual_knn, mst
from spatial_trees.metrics import MetricSpec, normalize_lp_metric
from spatial_trees.types import Points, SplitRuleName


def _pairwise_distances(refs: Points, queries: Points, metric: MetricSpec) -> Points:
    diff = np.abs(queries[:, None, :] - refs[None, :, :])
    name, p = normalize_lp_metric(metric)
    if name == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=2))
    if name == "manhattan":
        return np.sum(diff, axis=2)
    if name == "chebyshev":
        return np.max(diff, axis=2)
    order = 2.0 if p is None else p
    return np.power(np.sum(np.power(diff, order), axis=2), 1.0 / order)


def test_kdtree_matches_brute_force_oracle() -> None:
    rng = np.random.default_rng(42)
    metrics: tuple[MetricSpec, ...] = (
        "euclidean",
        "manhattan",
        "chebyshev",
        Minkowski(3.0),
    )
    split_rules: tuple[SplitRuleName, ...] = ("sliding_midpoint", "median")
    dims = (1, 2, 3, 8)
    leaf_sizes = (1, 8, 32)

    for dim in dims:
        refs = rng.uniform(-10.0, 10.0, size=(120, dim))
        queries = rng.uniform(-10.0, 10.0, size=(25, dim))
        radius = 2.5 if dim == 1 else 7.5
        for metric in metrics:
            dmat = _pairwise_distances(refs, queries, metric)
            k = 6
            oracle_idx = np.argsort(dmat, axis=1, kind="stable")[:, :k]
            oracle_dist = np.take_along_axis(dmat, oracle_idx, axis=1)

            for rule, leaf_size in itertools.product(split_rules, leaf_sizes):
                tree = KdTree(refs, metric=metric, leaf_size=leaf_size, split_rule=rule)
                res = tree.query_knn(queries, k=k)
                assert res.indices.shape == (25, k)
                assert res.distances.shape == (25, k)
                assert np.allclose(res.distances, oracle_dist, atol=1e-11, rtol=0.0)
                assert np.array_equal(res.indices, oracle_idx)

                graph = tree.query_radius(queries, radius=radius)
                assert graph.num_rows == 25
                for qi in range(25):
                    row_idx, row_dist = graph.row(qi)
                    mask = dmat[qi] <= radius
                    exp_idx = np.flatnonzero(mask)
                    order = np.lexsort((exp_idx, dmat[qi, exp_idx]))
                    exp_idx = exp_idx[order]
                    exp_dist = dmat[qi, exp_idx]
                    assert np.array_equal(row_idx, exp_idx)
                    assert np.allclose(row_dist, exp_dist, atol=1e-11, rtol=0.0)


def test_kdtree_degenerate_and_boundary_inputs() -> None:
    queries = np.array([[0.0, 0.0], [5.0, -5.0]])

    # Empty reference set (n = 0).
    empty = np.zeros((0, 2), dtype=np.float64)
    empty_tree = KdTree(empty, leaf_size=4)
    assert len(empty_tree) == 0
    assert empty_tree.n_nodes == 0
    assert empty_tree.query_knn(queries, k=3).indices.shape == (2, 0)
    assert empty_tree.query_radius(queries, radius=1.0).nnz == 0

    # Singleton (n = 1) with k > n and k == 0.
    single = np.array([[1.5, -2.5]])
    single_tree = KdTree(single, leaf_size=2, split_rule="median")
    assert len(single_tree) == 1
    assert single_tree.query_knn(queries, k=5).indices.tolist() == [[0], [0]]
    assert single_tree.query_knn(queries, k=0).indices.shape == (2, 0)

    # All-identical points with r = 0 and r = inf.
    dup = np.full((24, 2), -3.25)
    dup_tree = KdTree(dup, leaf_size=4)
    assert dup_tree.n_nodes == 1
    rad0 = dup_tree.query_radius([[-3.25, -3.25]], radius=0.0)
    assert rad0.nnz == 24
    assert np.all(rad0.data == 0.0)
    rad_inf = dup_tree.query_radius(queries, radius=math.inf)
    assert rad_inf.nnz == 48

    # Collinear points and negative coordinates.
    t = np.linspace(-5.0, 5.0, 30)
    collinear = np.column_stack([t, -2.0 * t])
    col_tree = KdTree(collinear, leaf_size=3)
    dmat = _pairwise_distances(collinear, queries, "euclidean")
    exp_idx = np.argsort(dmat, axis=1, kind="stable")[:, :4]
    got = col_tree.query_knn(queries, k=4)
    assert np.array_equal(got.indices, exp_idx)


def test_kdtree_dtypes_strided_views_and_structure_invariants() -> None:
    base = np.arange(40, dtype=np.int64).reshape(20, 2) - 10
    variants = (
        base,
        base.astype(np.float32),
        base.astype(np.float64),
        base.astype(np.float64)[::2],
        base.tolist(),
    )
    ref_tree = KdTree(base.astype(np.float64), leaf_size=4)
    ref_res = ref_tree.query_knn([[0, 0]], k=3)
    for arr in variants:
        tree = KdTree(arr, leaf_size=4)
        res = tree.query_knn([[0, 0]], k=3)
        assert res.indices.shape[1] == 3
        if len(tree) == 20:
            assert np.array_equal(res.indices, ref_res.indices)
            assert np.allclose(res.distances, ref_res.distances, atol=1e-6)

    struct = ref_tree.structure()
    assert struct.n_points == 20
    assert struct.dim == 2
    assert struct.parent[0] == -1
    leaves = struct.left < 0
    assert int(np.sum(struct.counts[leaves])) == struct.n_points
    for nid in range(1, struct.n_nodes):
        pid = int(struct.parent[nid])
        assert np.all(struct.aabb_mins[nid] >= struct.aabb_mins[pid] - 1e-12)
        assert np.all(struct.aabb_maxs[nid] <= struct.aabb_maxs[pid] + 1e-12)
    assert "KdTree(" in repr(ref_tree)


def test_kdtree_and_metric_validation_errors() -> None:
    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    tree = KdTree(pts)

    assert Minkowski(1.0).name == "manhattan"
    assert Minkowski(2.0).name == "euclidean"
    assert Minkowski(math.inf).name == "chebyshev"
    assert Minkowski(3.5).name == "minkowski(3.5)"
    assert KdTree(pts, metric="minkowski", p=math.inf).metric == "chebyshev"
    assert KdTree(pts, metric=Minkowski(math.inf)).metric == "chebyshev"

    invalid_calls = (
        lambda: KdTree(np.array([1.0, 2.0])),
        lambda: KdTree(np.zeros((2, 0))),
        lambda: KdTree(np.array([[0.0, math.nan]])),
        lambda: KdTree(pts, leaf_size=0),
        lambda: KdTree(pts, split_rule="invalid"),  # pyrefly: ignore[bad-argument-type]
        lambda: KdTree(pts, metric="cosine"),
        lambda: KdTree(pts, metric="euclidean", p=3.0),
        lambda: KdTree(pts, metric=Minkowski(3.0), p=3.0),
        lambda: Minkowski(0.5),
        lambda: tree.query_knn(pts, k=-1),
        lambda: tree.query_knn(np.zeros((1, 3)), k=1),
        lambda: tree.query_radius(pts, radius=-0.1),
        lambda: tree.query_radius(pts, radius=math.nan),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()

    graph = tree.query_radius(pts, radius=0.5)
    with pytest.raises(IndexError):
        graph.row(5)


def test_kdtree_copy_data_false_and_all_k_sinks_and_dims() -> None:
    rng = np.random.default_rng(123)
    metrics: tuple[MetricSpec, ...] = ("euclidean", "manhattan", "chebyshev", Minkowski(3.0))
    for dim in (1, 2, 3, 4, 8, 16):
        refs = np.ascontiguousarray(rng.uniform(-5.0, 5.0, size=(80, dim)), dtype=np.float64)
        queries = np.ascontiguousarray(rng.uniform(-5.0, 5.0, size=(12, dim)), dtype=np.float64)
        low = np.full(dim, -2.0)
        high = np.full(dim, 2.0)
        for metric in metrics:
            owned = KdTree(refs, metric=metric, leaf_size=8, copy_data=True)
            borrowed = KdTree(refs, metric=metric, leaf_size=8, copy_data=False)
            assert owned.copy_data is True
            assert borrowed.copy_data is False
            assert np.array_equal(owned.points, borrowed.points)
            assert owned.bounds is not None and borrowed.bounds is not None
            assert np.allclose(owned.bounds[0], borrowed.bounds[0])
            assert np.allclose(owned.bounds[1], borrowed.bounds[1])

            for k in (1, 6, 40):
                res_o = owned.query_knn(queries, k=k)
                res_b = borrowed.query_knn(queries, k=k)
                assert np.array_equal(res_o.indices, res_b.indices)
                assert np.allclose(res_o.distances, res_b.distances, atol=1e-12, rtol=0.0)

            res_approx = borrowed.query_knn(queries, k=5, eps=0.25)
            res_exact = owned.query_knn(queries, k=5, eps=0.0)
            assert np.all(res_approx.distances <= res_exact.distances * 1.25 + 1e-11)

            radius = 3.0 if dim <= 4 else 6.0
            rad_o = owned.query_radius(queries, radius=radius)
            rad_b = borrowed.query_radius(queries, radius=radius)
            assert np.array_equal(rad_o.indptr, rad_b.indptr)
            assert np.array_equal(rad_o.indices, rad_b.indices)
            assert np.allclose(rad_o.data, rad_b.data, atol=1e-12, rtol=0.0)

            cnt_o = owned.count_radius(queries, radius=radius)
            cnt_b = borrowed.count_radius(queries, radius=radius)
            assert np.array_equal(cnt_o, cnt_b)
            assert np.array_equal(cnt_b, np.diff(rad_b.indptr))

            box_o = owned.query_box(low, high)
            box_b = borrowed.query_box(low, high)
            expected_box = np.flatnonzero(np.all((refs >= low) & (refs <= high), axis=1))
            assert np.array_equal(box_o, expected_box)
            assert np.array_equal(box_b, expected_box)

    # Verify borrowed tree pins its backing NumPy buffer after caller drops its reference,
    # and works seamlessly with compact("veb"), dual_knn, and mst.
    pts_ephemeral = rng.normal(size=(60, 4))
    expected_pts = pts_ephemeral.copy()
    borrowed_only = KdTree(pts_ephemeral, leaf_size=6, layout="veb", copy_data=False)
    del pts_ephemeral
    gc.collect()
    assert np.array_equal(borrowed_only.points, expected_pts)
    dk = dual_knn(borrowed_only, k=4)
    sk = borrowed_only.query_knn(expected_pts, k=4)
    assert np.allclose(dk.distances, sk.distances, atol=1e-12)
    emst_b = mst(borrowed_only)
    emst_o = mst(KdTree(expected_pts, leaf_size=6, copy_data=True))
    assert abs(emst_b.total_weight - emst_o.total_weight) < 1e-11
