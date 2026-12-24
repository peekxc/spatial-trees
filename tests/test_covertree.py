"""Invariant, dynamic update, and cross-metric oracle tests for `CoverTree`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import (
    CoverTree,
    KdTree,
    Minkowski,
    MutualReachability,
    dual_knn,
    dual_radius_graph,
    mst,
)
from spatial_trees.metrics import MetricSpec
from tests._oracles import assert_radius_rows, knn_oracle, kruskal, pairwise


def test_covertree_queries_and_mst_across_metrics() -> None:
    rng = np.random.default_rng(31)
    refs = rng.normal(size=(90, 4))
    queries = rng.normal(size=(20, 4))
    metrics: tuple[MetricSpec, ...] = (
        "euclidean",
        "manhattan",
        "chebyshev",
        Minkowski(3.0),
        "cosine",
    )

    for base in (1.3, 2.0):
        for metric in metrics:
            tree = CoverTree(refs, metric=metric, base=base)
            tree.verify_invariants()
            dmat_q = pairwise(queries, refs, metric)
            k = 5
            exp_idx, exp_dist = knn_oracle(dmat_q, k)

            knn = tree.query_knn(queries, k=k)
            assert np.allclose(knn.distances, exp_dist, atol=1e-10)

            radius = 0.9 if metric == "cosine" else 2.2
            rad = tree.query_radius(queries, radius=radius)
            assert_radius_rows(rad, dmat_q, radius, atol=1e-10)

            # Dual-tree MST on CoverTree matches Kruskal oracle.
            dmat_rr = pairwise(refs, refs, metric)
            oracle_w = float(kruskal(dmat_rr)[1].sum())
            res = mst(tree)
            assert res.edges.shape == (refs.shape[0] - 1, 2)
            assert res.total_weight == pytest.approx(oracle_w, abs=1e-9)

    # Auto-dispatch for cosine and MutualReachability via mst(pts, metric=...).
    cos_res = mst(refs, metric="cosine")
    assert cos_res.total_weight == pytest.approx(
        float(kruskal(pairwise(refs, refs, "cosine"))[1].sum()),
        abs=1e-9,
    )
    mr_ct = mst(refs, metric=MutualReachability(k=4, base="cosine"), tree="covertree")
    assert mr_ct.edges.shape == (refs.shape[0] - 1, 2)


def test_covertree_precomputed_and_dual_pruning_soundness() -> None:
    rng = np.random.default_rng(37)
    pts = np.vstack(
        [
            rng.normal(loc=[-8.0, 0.0], scale=0.5, size=(40, 2)),
            rng.normal(loc=[8.0, 0.0], scale=0.5, size=(40, 2)),
        ]
    )
    dmat = pairwise(pts, pts)
    iu, iv = np.triu_indices(pts.shape[0], k=1)
    condensed = dmat[iu, iv]

    t_sq = CoverTree.from_precomputed(dmat, base=1.3)
    t_cond = CoverTree.from_precomputed(condensed, base=1.3)
    t_sq.verify_invariants()
    t_cond.verify_invariants()
    assert t_sq.dim == 0
    assert t_sq.metric == "precomputed"

    unpruned_knn = dual_knn(t_sq, k=4, pruning=False, exclude_self=True)
    pruned_knn = dual_knn(t_sq, k=4, pruning=True, exclude_self=True)
    assert pruned_knn.stats is not None and unpruned_knn.stats is not None
    assert np.allclose(pruned_knn.distances, unpruned_knn.distances, atol=1e-11)
    assert pruned_knn.stats.base_cases < unpruned_knn.stats.base_cases

    rad_sq = dual_radius_graph(t_sq, radius=1.0, exclude_self=True)
    rad_cond = dual_radius_graph(t_cond, radius=1.0, exclude_self=True)
    assert np.array_equal(rad_sq.indptr, rad_cond.indptr)
    assert np.array_equal(rad_sq.indices, rad_cond.indices)

    oracle_w = float(kruskal(dmat)[1].sum())
    assert mst(t_sq).total_weight == pytest.approx(oracle_w, abs=1e-9)
    assert mst(t_cond).total_weight == pytest.approx(oracle_w, abs=1e-9)


def test_covertree_dynamic_insert_remove_and_invariants() -> None:
    rng = np.random.default_rng(41)
    live = rng.uniform(-5.0, 5.0, size=(25, 3))
    tree = CoverTree(live, metric="euclidean", base=1.3)
    tree.verify_invariants()

    additions = np.vstack(
        [
            live[0:1],
            np.array([[100.0, -80.0, 40.0]]),
            rng.uniform(-5.0, 5.0, size=(12, 3)),
        ]
    )
    for row in additions:
        assigned = tree.insert(row)
        assert assigned == live.shape[0]
        live = np.vstack([live, row[None, :]])
        tree.verify_invariants()

    for rm_idx in (0, 5, 0, 10, 2, 14, 0):
        tree.remove(rm_idx)
        live = np.delete(live, rm_idx, axis=0)
        assert len(tree) == live.shape[0]
        tree.verify_invariants()

    tree.compact()
    queries = rng.uniform(-5.0, 5.0, size=(15, 3))
    dmat = pairwise(queries, live)
    exp_idx, exp_dist = knn_oracle(dmat, 4)
    got = tree.query_knn(queries, k=4)
    assert np.allclose(got.distances, exp_dist, atol=1e-11)
    assert np.array_equal(got.indices, exp_idx)


def test_covertree_degeneracies_and_validation() -> None:
    empty = CoverTree(np.zeros((0, 2)))
    assert len(empty) == 0
    assert empty.n_nodes == 0
    assert empty.query_knn([[0.0, 0.0]], k=3).indices.shape == (1, 0)
    assert empty.query_radius([[0.0, 0.0]], radius=1.0).nnz == 0
    assert "CoverTree(" in repr(empty)

    empty_pre = CoverTree.from_precomputed([], n_points=0)
    single_pre = CoverTree.from_precomputed([], n_points=1)
    assert len(empty_pre) == 0 and len(single_pre) == 1

    dup = CoverTree(np.full((12, 2), 1.5))
    dup.verify_invariants()
    assert dup.n_nodes == 1
    assert dup.query_radius([[1.5, 1.5]], radius=0.0).nnz == 12
    assert dup.query_radius([[0.0, 0.0]], radius=math.inf).nnz == 12

    pts = np.array([[0.0, 0.0], [1.0, 0.0]])
    ct = CoverTree(pts)
    kd = KdTree(pts)
    pre = CoverTree.from_precomputed([[0.0, 1.0], [1.0, 0.0]])
    pre2 = CoverTree.from_precomputed([[0.0, 1.0], [1.0, 0.0]])

    invalid_calls = (
        lambda: CoverTree(pts, base=1.0),
        lambda: CoverTree(pts, base=math.nan),
        lambda: CoverTree(pts, metric="cosine", p=2.0),
        lambda: CoverTree(pts, metric="unknown"),
        lambda: CoverTree.from_precomputed(np.zeros((2, 3))),
        lambda: CoverTree.from_precomputed(np.array([1.0, 2.0])),
        lambda: CoverTree.from_precomputed(np.array([-1.0])),
        lambda: pre.insert([0.0, 0.0]),
        lambda: pre.remove(0),
        lambda: pre.query_knn(pts, k=1),
        lambda: pre.query_radius(pts, radius=1.0),
        lambda: ct.insert([1.0]),
        lambda: ct.remove(99),
        lambda: dual_knn(ct, kd, k=1),
        lambda: dual_knn(pre, pre2, k=1),
    )
    for fn in invalid_calls:
        with pytest.raises(ValueError):
            fn()
