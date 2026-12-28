"""Mathematical invariant and oracle tests for cluster trees, RSL, FOSC, and HDBSCAN."""

from __future__ import annotations

import numpy as np
import pytest

from spatial_trees import (
    ClusterHierarchy,
    CondensedTree,
    DensityClusterTree,
    cluster_tree,
    data,
    density_cluster_tree,
    eom_stability,
    fosc,
    hdbscan,
    leaf_objective,
    merge_distortion,
    merge_heights,
    rsl,
    to_svg,
)


def _all_antichains(tree: CondensedTree, cid: int, *, allow_root: bool) -> list[tuple[int, ...]]:
    """Brute-force enumerate all valid cluster-tree antichains (Campello et al. 2013)."""
    kids = tree.nodes[cid].children
    out: list[tuple[int, ...]] = []
    if cid != 0 or allow_root:
        out.append((cid,))
    if kids:
        child_lists = [_all_antichains(tree, k, allow_root=True) for k in kids]
        combos: list[tuple[int, ...]] = [()]
        for cl in child_lists:
            combos = [prev + nxt for prev in combos for nxt in cl]
        out.extend(combos)
    return out


def test_cluster_tree_linkage_dendrogram_and_rsl_invariants() -> None:
    pts = data.multi_density_blobs(160, seed=14)
    n = len(pts)

    for k_val, alpha_val in ((None, 1.0), (6, 1.0), (6, 0.7)):
        h = cluster_tree(pts, k=k_val, alpha=alpha_val)
        assert isinstance(h, ClusterHierarchy)
        assert h.n_points == n
        link = h.to_linkage()
        assert link.shape == (n - 1, 4)
        # Merge heights must be monotonically non-decreasing, final merge spans all n points.
        assert bool(np.all(np.diff(link[:, 2]) >= -1e-12))
        assert int(link[-1, 3]) == n

        # Dendrogram leaf order must be a bijection onto 0..n-1.
        dend = h.to_dendrogram()
        assert dend.leaves.shape == (n,)
        assert np.array_equal(np.sort(dend.leaves), np.arange(n))
        assert dend.icoord.shape == (n - 1, 4)
        assert dend.dcoord.shape == (n - 1, 4)
        assert "<svg" in to_svg(h)

    # RSL convenience wrapper and level-set cut monotonicity.
    h_rsl = rsl(pts, k=6, alpha=0.8)
    cut_tight = h_rsl.cut(0.25, min_cluster_size=10)
    cut_wide = h_rsl.cut(5.0, min_cluster_size=10)
    assert cut_tight.shape == (n,)
    assert int(cut_wide.max() + 1) == 1
    assert int(np.count_nonzero(cut_wide == -1)) == 0


def test_fosc_matches_bruteforce_antichain_and_semi_supervised_constraints() -> None:
    pts = data.multi_density_blobs(200, seed=14)
    res = hdbscan(pts, min_cluster_size=15, min_samples=6)
    assert res.n_clusters == 3
    assert int(np.count_nonzero(res.labels == -1)) > 0

    # Verify FOSC DP equals brute-force optimal antichain across multiple additive objectives.
    ct = res.condensed
    antichains = _all_antichains(ct, 0, allow_root=False)
    objectives = (
        eom_stability,
        leaf_objective,
        lambda node, _t: float(node.size) * (node.birth_lambda + 0.1),
    )
    for obj in objectives:
        sol = fosc(ct, objective=obj)
        scores = np.array([obj(node, ct) for node in ct.nodes], dtype=np.float64)
        sol_val = float(sum(scores[c] for c in sol.selected_clusters))
        best_val = max(float(sum(scores[c] for c in ac)) for ac in antichains)
        assert sol_val == pytest.approx(best_val, rel=1e-11, abs=1e-11)

        # Verify selected clusters are mutually disjoint (valid antichain).
        seen: set[int] = set()
        for cid in sol.selected_clusters:
            members = set(ct.descendant_points(cid).tolist())
            assert seen.isdisjoint(members)
            seen.update(members)

    # Semi-supervised FOSC: enforce cannot-link across sub-clusters of a forced split.
    ct_fine = res.hierarchy.condense(min_cluster_size=8) if res.hierarchy is not None else ct
    split_node = next((nd for nd in ct_fine.nodes[1:] if len(nd.children) == 2), None)
    if split_node is not None:
        p_left = int(ct_fine.descendant_points(split_node.children[0])[0])
        p_right = int(ct_fine.descendant_points(split_node.children[1])[0])
        ss_sep = fosc(ct_fine, cannot_link=[(p_left, p_right)])
        assert ss_sep.labels[p_left] != ss_sep.labels[p_right]
        ss_join = fosc(ct_fine, must_link=[(p_left, p_right)])
        assert ss_join.labels[p_left] == ss_join.labels[p_right]
        assert ss_join.labels[p_left] >= 0

    # Leaf extraction via hdbscan(selection="leaf") matches fosc(leaf_objective).
    res_leaf = hdbscan(pts, min_cluster_size=15, min_samples=6, selection="leaf")
    assert np.array_equal(res_leaf.labels, fosc(ct, objective=leaf_objective).labels)

    # Condensed tree layout and SVG visualization (both CondensedTree and ClusterResult).
    clayout = ct.to_layout()
    assert clayout.cluster_ids.size == len(ct.nodes)
    assert len(clayout.profiles) == len(ct.nodes)
    assert clayout.max_lambda > 0.0
    assert "<svg" in to_svg(ct)
    assert "<ellipse" in to_svg(res)


def test_cluster_non_euclidean_and_degenerate_inputs() -> None:
    rng = np.random.default_rng(7)
    geo = np.radians(
        np.vstack(
            [
                rng.normal([42.3, -71.1], 0.3, size=(25, 2)),
                rng.normal([51.5, -0.1], 0.3, size=(25, 2)),
            ]
        )
    )
    res_geo = hdbscan(geo, min_cluster_size=10, min_samples=5, metric="haversine")
    assert res_geo.n_clusters == 2

    # Empty, singleton, and tiny clouds.
    for n_small in (0, 1, 3):
        tiny = np.zeros((n_small, 2), dtype=np.float64)
        h_small = cluster_tree(tiny, k=None)
        assert h_small.n_points == n_small
        assert h_small.to_linkage().shape == (max(0, n_small - 1), 4)
        assert h_small.to_dendrogram().leaves.shape == (n_small,)
        assert "<svg" in to_svg(h_small)
        r_small = hdbscan(tiny, min_cluster_size=5, min_samples=1)
        assert r_small.labels.shape == (n_small,)

    with pytest.raises(ValueError):
        cluster_tree(data.gaussian_modes(20), k=5, alpha=1.5)
    with pytest.raises(ValueError):
        hdbscan(data.gaussian_modes(20), selection="invalid")  # pyrefly: ignore[bad-argument-type]


def test_density_cluster_tree_exact_modes_saddles_and_svg() -> None:
    x = np.linspace(-5.0, 5.5, 600)
    p = (
        0.38 * np.exp(-0.5 * ((x + 2.5) / 0.65) ** 2) / (np.sqrt(2.0 * np.pi) * 0.65)
        + 0.34 * np.exp(-0.5 * ((x - 0.3) / 0.55) ** 2) / (np.sqrt(2.0 * np.pi) * 0.55)
        + 0.28 * np.exp(-0.5 * ((x - 2.3) / 0.58) ** 2) / (np.sqrt(2.0 * np.pi) * 0.58)
    )
    dct = density_cluster_tree(x, p, slice_level=0.14)
    assert isinstance(dct, DensityClusterTree)
    assert dct.mode_x.size == 3
    assert dct.merges.shape == (2, 4)
    # Merges ordered descending by saddle height: higher saddle between right two modes first.
    lam_hi, lam_lo = float(dct.merges[0, 2]), float(dct.merges[1, 2])
    assert lam_hi > lam_lo > 0.0
    assert len(dct.level_set_intervals(0.14)) == 3
    assert len(dct.level_set_intervals(0.5 * (lam_hi + lam_lo))) == 2
    assert len(dct.level_set_intervals(0.5 * lam_lo)) == 1

    # Ultrametricity and symmetry of exact 1D merge heights.
    probe = np.array([-2.5, -2.2, 0.3, 2.3])
    mat = dct.merge_height_matrix(probe)
    assert mat.shape == (4, 4)
    assert np.allclose(mat, mat.T)
    assert mat[0, 1] > mat[2, 3] > mat[0, 2]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                assert mat[i, k] >= min(mat[i, j], mat[j, k]) - 1e-12

    svg = to_svg(dct)
    assert "<svg" in svg
    assert "Exact cluster tree T(p)" in svg
    assert "m1" in svg and "m3" in svg


def test_consistent_pruning_and_merge_distortion_invariants() -> None:
    rng = np.random.default_rng(42)
    # Two large clusters plus one compact small high-density cluster (only 9 points).
    pts = np.vstack(
        [
            rng.normal([-3.0, 0.0], 0.55, size=(70, 2)),
            rng.normal([3.0, 0.0], 0.55, size=(70, 2)),
            rng.normal([0.0, 2.8], 0.12, size=(9, 2)),
        ]
    )
    h = rsl(pts, k=7, alpha=1.0)
    # Cardinality condensation with min_cluster_size=15 cannot isolate a 9-point dense peak,
    # whereas density-contrast pruning preserves all 3 salient high-density modes!
    res_sz = fosc(h.condense(min_cluster_size=15), objective=eom_stability)
    assert res_sz.n_clusters == 2

    pruned = h.prune(scale_ratio=2.0)
    res_pruned = fosc(pruned, objective=leaf_objective)
    assert res_pruned.n_clusters == 3
    small_lbls = set(res_pruned.labels[140:].tolist())
    assert len(small_lbls) == 1 and -1 not in small_lbls
    big_lbls = set(res_pruned.labels[:140].tolist()) - {-1}
    assert small_lbls.isdisjoint(big_lbls)
    assert "<svg" in to_svg(pruned)

    # Monotonicity in scale_ratio and epsilon.
    p_loose = h.prune(scale_ratio=1.15)
    p_strict = h.prune(scale_ratio=3.0)
    assert len(p_strict.nodes) <= len(p_loose.nodes)

    e_loose = h.prune(epsilon=0.002)
    e_strict = h.prune(epsilon=0.5)
    assert len(e_strict.nodes) <= len(e_loose.nodes)

    # Validation checks on prune parameters.
    with pytest.raises(ValueError):
        h.prune(scale_ratio=1.5, epsilon=0.1)
    with pytest.raises(ValueError):
        h.prune(scale_ratio=0.9)
    with pytest.raises(ValueError):
        h.prune(epsilon=-0.1)

    # Merge heights & Eldridge-Belkin-Wang merge distortion metric axioms.
    h_sl = cluster_tree(pts, k=None)
    h_rsl2 = rsl(pts, k=8, alpha=1.0)
    m_mat = merge_heights(h, density_scale=True)
    assert m_mat.shape == (len(pts), len(pts))
    assert np.allclose(m_mat, m_mat.T)
    assert merge_distortion(h, h, density_scale=True) == 0.0
    d12 = merge_distortion(h, h_rsl2, density_scale=True)
    d23 = merge_distortion(h_rsl2, h_sl, density_scale=True)
    d13 = merge_distortion(h, h_sl, density_scale=True)
    assert d12 >= 0.0
    assert d13 <= d12 + d23 + 1e-12

    # 1D merge distortion against exact DensityClusterTree shrinks as n and k grow.
    gx = np.linspace(-5.0, 5.0, 400)
    gp = 0.5 * np.exp(-0.5 * ((gx + 1.65) / 0.78) ** 2) / (
        np.sqrt(2.0 * np.pi) * 0.78
    ) + 0.5 * np.exp(-0.5 * ((gx - 1.65) / 0.78) ** 2) / (np.sqrt(2.0 * np.pi) * 0.78)
    true_tree = density_cluster_tree(gx, gp)
    xs_sm = np.concatenate([rng.normal(-1.65, 0.78, 30), rng.normal(1.65, 0.78, 30)])[:, None]
    xs_lg = np.concatenate([rng.normal(-1.65, 0.78, 400), rng.normal(1.65, 0.78, 400)])[:, None]
    dm_sm = merge_distortion(rsl(xs_sm, k=5), true_tree, density_scale=True)
    dm_lg = merge_distortion(rsl(xs_lg, k=40), true_tree, density_scale=True)
    assert np.isfinite(dm_sm) and np.isfinite(dm_lg)
    assert dm_lg < 0.5 * dm_sm and dm_lg < 0.30
