"""Mathematical invariant and oracle tests for `kde`, `meanshift`, and `data` modules."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spatial_trees import (
    data,
    kde,
    mean_shift,
    nadaraya_watson,
    scott_cholesky,
    silverman_cholesky,
)


def test_kde_matches_exact_oracles_across_kernels_and_bandwidths() -> None:
    pts = data.gaussian_modes(120, std=0.7, seed=11)
    chol = scott_cholesky(pts)
    assert chol.shape == (2, 2)
    assert silverman_cholesky(pts).shape == (2, 2)

    # Full-covariance Scott FMM & Barnes-Hut vs. exact Gaussian KDE.
    exact = kde(pts, bandwidth="scott", kernel="gaussian", method="exact")
    for meth in ("fmm", "barnes_hut"):
        est = kde(pts, bandwidth="scott", kernel="gaussian", method=meth, theta=0.3)
        rel_err = float(np.linalg.norm(est - exact) / np.linalg.norm(exact))
        assert rel_err < 1.5e-2

    # All radial kernels match exact evaluation within tight FMM tolerance.
    for kern in ("gaussian", "laplace", "matern32", "cauchy"):
        est_k = kde(pts, bandwidth=0.9, kernel=kern, theta=0.3)
        ref_k = kde(pts, bandwidth=0.9, kernel=kern, method="exact")
        rel_k = float(np.linalg.norm(est_k - ref_k) / np.linalg.norm(ref_k))
        assert rel_k < 2.5e-2

    # Higher-dimensional compact-kernel KDE matches brute-force formulas and integrates to 1.
    compact_kernels = (
        "uniform",
        "boxcar",
        "flat",
        "triangular",
        "epanechnikov",
        "biweight",
        "quartic",
        "triweight",
        "tricube",
        "cosine",
    )
    rng = np.random.default_rng(5)
    pts_3d = rng.normal(0.0, 1.0, size=(80, 3))
    r = 1.2
    box = kde(pts_3d, bandwidth=r, kernel="boxcar")
    dmat = np.linalg.norm(pts_3d[:, None, :] - pts_3d[None, :, :], axis=-1)
    exp_box = (dmat <= r + 1e-12).sum(axis=1) / (len(pts_3d) * (4.0 / 3.0) * math.pi * (r**3))
    assert np.allclose(box, exp_box, atol=1e-12)

    # Verify normalized 1D and 2D integrals equal 1.0 across all compact kernels.
    grid_1d = np.linspace(-2.5, 2.5, 2001)[:, None]
    dx = float(grid_1d[1, 0] - grid_1d[0, 0])
    gx = np.linspace(-2.2, 2.2, 121)
    xx, yy = np.meshgrid(gx, gx)
    grid_2d = np.column_stack([xx.ravel(), yy.ravel()])
    da = float(gx[1] - gx[0]) ** 2
    for ck in compact_kernels:
        p1 = kde(np.array([[0.0]]), grid_1d, bandwidth=1.0, kernel=ck)
        assert abs(float(np.sum(p1)) * dx - 1.0) < 2e-3, f"1D integral failed for {ck}"
        p2 = kde(np.array([[0.0, 0.0]]), grid_2d, bandwidth=1.0, kernel=ck)
        assert abs(float(np.sum(p2)) * da - 1.0) < 5e-3, f"2D integral failed for {ck}"
        # Custom non-negative weights and Nadaraya-Watson also work for every compact kernel.
        w_pos = rng.uniform(0.5, 2.0, size=len(pts_3d))
        raw_w = kde(pts_3d, bandwidth=1.5, kernel=ck, weights=w_pos, normalize=False)
        assert raw_w.shape == (len(pts_3d),) and bool(np.all(raw_w > 0.0))

    nw_ep = nadaraya_watson(pts, np.sin(pts[:, 0]), bandwidth=1.5, kernel="epanechnikov")
    assert nw_ep.shape == (len(pts),) and bool(np.all(np.isfinite(nw_ep)))

    # Nadaraya-Watson with signed/negative responses matches exact weighted ratio.
    y = np.sin(pts[:, 0]) - 2.5 * np.cos(pts[:, 1])
    nw_est = nadaraya_watson(pts, y, bandwidth=0.8, theta=0.25)
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    w = np.exp(-0.5 * d2 / (0.8 * 0.8))
    nw_ref = (w @ y) / w.sum(axis=1)
    assert float(np.max(np.abs(nw_est - nw_ref))) < 1e-2


def test_mean_shift_variants_and_degeneracies() -> None:
    pts = data.gaussian_modes(160, std=0.65, seed=11)

    # Smooth Gaussian (isotropic & Scott full-covariance), flat-ball, bin-seeded, blurring.
    res_iso = mean_shift(pts, bandwidth=1.0, kernel="gaussian", return_history=True)
    assert res_iso.n_modes == 4
    assert res_iso.labels.shape == (160,)
    assert res_iso.history is not None and len(res_iso.history) == res_iso.n_iter + 1

    res_scott = mean_shift(pts, bandwidth="scott", kernel="gaussian")
    assert res_scott.n_modes == 4

    res_flat = mean_shift(pts, bandwidth=2.0, kernel="flat")
    assert res_flat.n_modes == 4

    res_bin = mean_shift(pts, bandwidth=1.0, kernel="gaussian", bin_seeding=True)
    assert res_bin.n_modes == 4
    assert res_bin.labels.shape == (160,)

    # min_bin_freq filtering reduces seed count while preserving modes (and falls back cleanly).
    res_bin_freq = mean_shift(
        pts, bandwidth=1.0, kernel="gaussian", bin_seeding=True, min_bin_freq=3
    )
    assert res_bin_freq.n_modes == 4
    assert len(res_bin_freq.shifted) <= len(res_bin.shifted)
    res_bin_hi = mean_shift(pts, bandwidth=1.0, kernel="flat", bin_seeding=True, min_bin_freq=9999)
    assert res_bin_hi.n_modes >= 1 and res_bin_hi.labels.shape == (160,)

    # All 7 compactly supported kernels recover all 4 modes (all-points, binned, and blurred).
    for ck in (
        "uniform",
        "boxcar",
        "triangular",
        "epanechnikov",
        "biweight",
        "quartic",
        "triweight",
        "tricube",
        "cosine",
    ):
        r_ck = mean_shift(pts, bandwidth=2.4, kernel=ck, return_history=True)
        assert r_ck.n_modes == 4, f"compact kernel {ck} found {r_ck.n_modes} modes"
        assert r_ck.history is not None and len(r_ck.history) == r_ck.n_iter + 1
        r_ck_bin = mean_shift(pts, bandwidth=2.4, kernel=ck, bin_seeding=True)
        assert r_ck_bin.n_modes == 4
        r_ck_blur = mean_shift(pts, bandwidth=2.4, kernel=ck, blur=True, max_iter=15)
        assert r_ck_blur.n_modes == 4

    # Verify _merge_modes ball-peeling matches exact connected components on chained bridges.
    from spatial_trees.meanshift import _merge_modes

    chain = np.column_stack([np.linspace(0.0, 4.0, 9), np.zeros(9)])
    bridged = np.vstack([chain, chain + np.array([10.0, 0.0])])
    modes_ch, comp_ch = _merge_modes(bridged, radius=0.6)
    assert len(modes_ch) == 2
    assert len(set(comp_ch[:9].tolist())) == 1 and len(set(comp_ch[9:].tolist())) == 1
    assert comp_ch[0] != comp_ch[9]

    res_blur = mean_shift(pts, bandwidth=1.0, kernel="gaussian", blur=True, max_iter=12)
    assert res_blur.n_modes == 4
    assert res_blur.n_iter < res_iso.n_iter
    diff_blur = res_blur.shifted - res_blur.modes[res_blur.labels]
    assert float(np.max(np.linalg.norm(diff_blur, axis=1))) < 1e-2

    # Non-convex moons converge cleanly to 2 modes.
    moons = data.two_moons(144, seed=11)
    res_m = mean_shift(moons, bandwidth=1.15, merge_radius=0.65)
    assert res_m.n_modes == 2

    # Arbitrary dimension (d=3) flat-ball and smooth Gaussian both work.
    rng = np.random.default_rng(19)
    c3 = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    pts_3d = c3[rng.integers(0, 2, size=60)] + rng.normal(0.0, 0.4, size=(60, 3))
    assert mean_shift(pts_3d, bandwidth=1.0, kernel="gaussian").n_modes == 2
    assert mean_shift(pts_3d, bandwidth=1.8, kernel="flat").n_modes == 2

    # Empty input safety.
    empty = np.zeros((0, 2), dtype=np.float64)
    assert kde(empty, bandwidth=1.0).shape == (0,)
    assert mean_shift(empty, bandwidth=1.0).n_modes == 0

    # Synthetic dataset generators smoke check.
    assert data.coastal_bay(40).shape == (40, 2)
    assert data.clustered_stations(40).shape == (40, 2)
    assert data.rare_modes(100).shape == (100, 2)
    for gen in (
        data.bivariate_normals,
        data.concentric_rings,
        data.varied_density,
        data.clusterable_shapes,
        data.chameleon_shapes,
    ):
        assert gen(60).shape == (60, 2)
        assert gen(0).shape == (0, 2)

    with pytest.raises(ValueError):
        mean_shift(pts, bandwidth=1.0, blur=True, bin_seeding=True)
    with pytest.raises(ValueError):
        mean_shift(pts, bandwidth=1.0, bin_seeding=True, min_bin_freq=0)
    with pytest.raises(ValueError):
        kde(pts, bandwidth="scott", kernel="laplace")
