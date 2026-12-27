"""Contains deterministic synthetic point-cloud generators for examples and validation."""

from __future__ import annotations

import numpy as np

from .types import Points
from .utility import ensure


def gaussian_modes(
    n: int = 320,
    *,
    centers: np.ndarray | None = None,
    std: float = 0.72,
    seed: int = 11,
) -> Points:
    """Generate a planar multimodal Gaussian mixture.

    Args:
        n: Total number of points to sample.
        centers: Optional ``(k, 2)`` mode centers; defaults to four well-separated modes.
        std: Isotropic Gaussian standard deviation around each mode.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    rng = np.random.default_rng(seed)
    c = (
        np.array([[-2.8, -1.8], [2.6, -1.5], [2.2, 2.6], [-2.2, 2.3]], dtype=np.float64)
        if centers is None
        else np.asarray(centers, dtype=np.float64)
    )
    if n == 0:
        return np.zeros((0, c.shape[1]), dtype=np.float64)
    idx = rng.integers(0, len(c), size=n)
    pts = c[idx] + rng.normal(0.0, std, size=(n, c.shape[1]))
    return np.ascontiguousarray(pts, dtype=np.float64)


def multi_density_blobs(n: int = 200, *, seed: int = 14) -> Points:
    """Generate a multi-density planar testbed with crescents, a tight blob, and uniform noise.

    This distribution combines two non-convex arcs, one compact high-density circular cluster,
    and uniform background clutter to illustrate density-based hierarchical clustering.

    Args:
        n: Total number of points to sample (split proportionally across structures).
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_arc = round(0.325 * n)
    n_blob = round(0.225 * n)
    n_noise = max(0, n - 2 * n_arc - n_blob)
    t1 = rng.uniform(0.0, np.pi, size=n_arc)
    arc1 = np.column_stack([np.cos(t1), np.sin(t1)]) + rng.normal(0.0, 0.08, size=(n_arc, 2))
    t2 = rng.uniform(0.0, np.pi, size=n_arc)
    arc2 = np.column_stack([1.0 - np.cos(t2), 0.45 - np.sin(t2)])
    arc2 += rng.normal(0.0, 0.08, size=(n_arc, 2))
    blob = rng.normal([2.65, 0.55], 0.16, size=(n_blob, 2))
    noise = rng.uniform([-1.4, -0.9], [3.3, 1.4], size=(n_noise, 2))
    return np.ascontiguousarray(np.vstack([arc1, arc2, blob, noise]), dtype=np.float64)


def two_moons(n: int = 144, *, noise: float = 0.26, seed: int = 11) -> Points:
    """Generate two interlocking non-convex crescents with smooth density peaks along each arc.

    Args:
        n: Total number of points (split evenly across the two crescents).
        noise: Isotropic Gaussian jitter added to each arc.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    a1 = np.clip(rng.normal(0.5 * np.pi, 0.65, size=n1), 0.12, np.pi - 0.12)
    a2 = np.clip(rng.normal(0.5 * np.pi, 0.65, size=n2), 0.12, np.pi - 0.12)
    m1 = np.column_stack([2.6 * np.cos(a1) - 0.9, 2.2 * np.sin(a1) - 0.2])
    m2 = np.column_stack([2.6 * np.cos(a2) + 0.9, -2.2 * np.sin(a2) + 0.6])
    pts = np.vstack([m1, m2]) + rng.normal(0.0, noise, size=(n, 2))
    return np.ascontiguousarray(pts, dtype=np.float64)


def coastal_bay(n: int = 64, *, radius: float = 5.0, jitter: float = 0.22, seed: int = 9) -> Points:
    """Generate stations arranged along a horseshoe bay to illustrate MST detours vs. spanners.

    Args:
        n: Number of stations along the shoreline arc.
        radius: Mean bay radius.
        jitter: Radial Gaussian perturbation.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.22 * np.pi, 1.78 * np.pi, n)
    rad = radius + rng.normal(0.0, jitter, size=n)
    pts = np.column_stack([rad * np.cos(theta), rad * np.sin(theta)])
    return np.ascontiguousarray(pts, dtype=np.float64)


def clustered_stations(
    n: int = 56,
    *,
    std: float = 1.05,
    seed: int = 9,
) -> Points:
    """Generate four spatially separated regional station clusters in the plane.

    Args:
        n: Total number of stations.
        std: Intra-cluster standard deviation.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    centers = np.array([[-4.5, -2.5], [4.2, -2.2], [3.8, 3.0], [-4.0, 2.8]], dtype=np.float64)
    return gaussian_modes(n, centers=centers, std=std, seed=seed)


def rare_modes(n: int = 400, *, seed: int = 41) -> Points:
    """Generate an imbalanced mixture combining one dominant cloud with two rare compact modes.

    Args:
        n: Total number of points.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_main = int(0.92 * n)
    n_r1 = max(1, (n - n_main) // 2)
    n_r2 = max(0, n - n_main - n_r1)
    pts = np.vstack(
        [
            rng.normal([0.0, 0.0], 1.5, size=(n_main, 2)),
            rng.normal([7.0, 5.0], 0.4, size=(n_r1, 2)),
            rng.normal([-6.5, 4.5], 0.4, size=(n_r2, 2)),
        ]
    )
    return np.ascontiguousarray(pts, dtype=np.float64)


def bivariate_normals(
    n: int = 200,
    *,
    separation: float = 3.4,
    std: float = 0.90,
    seed: int = 21,
) -> Points:
    """Generate an equal-weight mixture of two overlapping isotropic bivariate Gaussians.

    This distribution places two modes symmetrically along the anti-diagonal so that the exact
    population saddle point sits at the origin and the valley boundary is the line $y = x$.
    Samples are drawn in independent i.i.d. order so any prefix ``pts[:m]`` is a valid nested
    sample of size $m$.

    Args:
        n: Total number of points to sample.
        separation: Euclidean distance between the two component means.
        std: Common isotropic standard deviation of both components.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    delta = separation / (2.0 * np.sqrt(2.0))
    centers = np.array([[-delta, delta], [delta, -delta]], dtype=np.float64)
    comp = rng.integers(0, 2, size=n)
    pts = centers[comp] + rng.normal(0.0, std, size=(n, 2))
    return np.ascontiguousarray(pts, dtype=np.float64)


def concentric_rings(
    n: int = 200,
    *,
    inner_r: float = 0.9,
    outer_r: float = 2.4,
    noise: float = 0.11,
    seed: int = 27,
) -> Points:
    """Generate two concentric circular shells with isotropic Gaussian jitter.

    Args:
        n: Total number of points (split 40% inner ring, 60% outer ring).
        inner_r: Radius of the inner circle.
        outer_r: Radius of the outer circle.
        noise: Isotropic Gaussian perturbation standard deviation.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_in = round(0.40 * n)
    n_out = n - n_in
    t_in = np.linspace(0.0, 2.0 * np.pi, n_in, endpoint=False) + rng.normal(0.0, 0.04, size=n_in)
    t_out = np.linspace(0.0, 2.0 * np.pi, n_out, endpoint=False) + rng.normal(0.0, 0.03, size=n_out)
    r_in = np.column_stack([inner_r * np.cos(t_in), inner_r * np.sin(t_in)])
    r_out = np.column_stack([outer_r * np.cos(t_out), outer_r * np.sin(t_out)])
    pts = np.vstack([r_in, r_out]) + rng.normal(0.0, noise, size=(n, 2))
    return np.ascontiguousarray(pts, dtype=np.float64)


def varied_density(n: int = 200, *, seed: int = 33) -> Points:
    """Generate three Gaussian clusters with sharply different densities plus background noise.

    This distribution combines a compact high-density cluster, a medium-density cluster, a
    diffuse low-density cloud, and sparse uniform clutter to contrast global level-set cuts
    against multi-scale antichain extraction.

    Args:
        n: Total number of points to sample.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_tight = round(0.30 * n)
    n_med = round(0.30 * n)
    n_wide = round(0.30 * n)
    n_noise = max(0, n - n_tight - n_med - n_wide)
    c_tight = rng.normal([-2.4, 1.3], 0.16, size=(n_tight, 2))
    c_med = rng.normal([-0.4, -1.2], 0.42, size=(n_med, 2))
    c_wide = rng.normal([2.6, 0.7], 0.85, size=(n_wide, 2))
    clutter = rng.uniform([-3.4, -2.5], [4.4, 2.7], size=(n_noise, 2))
    return np.ascontiguousarray(np.vstack([c_tight, c_med, c_wide, clutter]), dtype=np.float64)


def clusterable_shapes(n: int = 320, *, seed: int = 42) -> Points:
    """Generate a mixed-shape planar dataset inspired by HDBSCAN's clusterable benchmark.

    This distribution combines two interlocking crescents, an elongated rotated streak, two
    blobs of differing density, and uniform background clutter to test variable-density
    hierarchical clustering.

    Args:
        n: Total number of points to sample.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n1 = round(0.19 * n)
    n2 = round(0.19 * n)
    n3 = round(0.18 * n)
    n4 = round(0.15 * n)
    n5 = round(0.14 * n)
    n_noise = max(0, n - n1 - n2 - n3 - n4 - n5)

    t1 = np.linspace(0.08 * np.pi, 0.92 * np.pi, n1)
    arc1 = np.column_stack([-2.4 + 1.15 * np.cos(t1), 0.7 + 1.05 * np.sin(t1)])
    arc1 += rng.normal(0.0, 0.09, size=(n1, 2))

    t2 = np.linspace(0.08 * np.pi, 0.92 * np.pi, n2)
    arc2 = np.column_stack([-1.35 - 1.15 * np.cos(t2), 0.85 - 1.05 * np.sin(t2)])
    arc2 += rng.normal(0.0, 0.09, size=(n2, 2))

    u = rng.uniform(-1.0, 1.0, size=n3)
    v = rng.normal(0.0, 0.14, size=n3)
    streak = np.column_stack([1.25 + 1.25 * u - 0.5 * v, -1.35 + 0.55 * u + 0.9 * v])

    tight = rng.normal([1.85, 1.45], 0.22, size=(n4, 2))
    diffuse = rng.normal([3.15, 0.15], 0.44, size=(n5, 2))
    clutter = rng.uniform([-3.8, -2.6], [4.3, 2.4], size=(n_noise, 2))
    return np.ascontiguousarray(
        np.vstack([arc1, arc2, streak, tight, diffuse, clutter]), dtype=np.float64
    )


def chameleon_shapes(n: int = 360, *, seed: int = 51) -> Points:
    """Generate six non-convex planar shapes with background clutter inspired by Chameleon DS3.

    This distribution combines a sinusoidal wave, a hollow C-shaped crescent wrapping a
    compact core, a tilted dense bar, two nearby blobs, and uniform background clutter.

    Args:
        n: Total number of points to sample.
        seed: Random number generator seed.

    Returns:
        ``(n, 2)`` C-contiguous ``float64`` coordinate array.
    """
    ensure(n >= 0, f"n must be non-negative, got {n}")
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_wave = round(0.20 * n)
    n_c = round(0.18 * n)
    n_core = round(0.11 * n)
    n_bar = round(0.15 * n)
    n_b1 = round(0.11 * n)
    n_b2 = round(0.11 * n)
    n_noise = max(0, n - n_wave - n_c - n_core - n_bar - n_b1 - n_b2)

    xw = np.linspace(-3.6, 0.4, n_wave)
    wave = np.column_stack([xw, -1.65 + 0.55 * np.sin(2.1 * xw)])
    wave += rng.normal(0.0, 0.085, size=(n_wave, 2))

    tc = np.linspace(0.32 * np.pi, 1.68 * np.pi, n_c)
    c_arc = np.column_stack([-2.15 + 1.15 * np.cos(tc), 1.05 + 1.10 * np.sin(tc)])
    c_arc += rng.normal(0.0, 0.08, size=(n_c, 2))

    core = rng.normal([-2.05, 1.05], 0.22, size=(n_core, 2))

    ub = rng.uniform(-1.0, 1.0, size=n_bar)
    vb = rng.normal(0.0, 0.11, size=n_bar)
    bar = np.column_stack([1.15 + 0.95 * ub - 0.65 * vb, 1.25 + 0.72 * ub + 0.78 * vb])

    b1 = rng.normal([2.45, -0.45], 0.28, size=(n_b1, 2))
    b2 = rng.normal([2.75, -1.85], 0.30, size=(n_b2, 2))
    clutter = rng.uniform([-4.0, -2.7], [3.8, 2.7], size=(n_noise, 2))
    return np.ascontiguousarray(
        np.vstack([wave, c_arc, core, bar, b1, b2, clutter]), dtype=np.float64
    )
