"""Contains kernel density estimation and Nadaraya–Watson kernel regression."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .dual_tree import dual_kernel_sum
from .kdtree import KdTree
from .quadtree import Gaussian, Laplace, Matern32, QuadTree, ScalarCauchy
from .types import CompactKernelName, Distances, Points, as_float_1d, as_points, validate_choice
from .utility import ensure, validate_positive_finite

type KdeKernelName = Literal[
    "gaussian",
    "laplace",
    "matern32",
    "cauchy",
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
]
type KdeMethodName = Literal["auto", "fmm", "barnes_hut", "exact"]
type BandwidthSpec = float | Literal["scott", "silverman"] | ArrayLike

type _RadialKernel = Gaussian | Laplace | Matern32 | ScalarCauchy

_COMPACT_KDE_KERNELS = frozenset(
    {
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
    }
)
_GL_NODES_16, _GL_WEIGHTS_16 = np.polynomial.legendre.leggauss(16)
_GL_U_01 = 0.5 * (_GL_NODES_16 + 1.0)
_GL_COS_WEIGHTS = 0.5 * _GL_WEIGHTS_16 * np.cos(0.5 * math.pi * _GL_U_01)


def scott_cholesky(points: ArrayLike) -> Points:
    """Compute the Cholesky factor $L$ of Scott's rule bandwidth covariance $\\Sigma = L L^\\top$.

    Args:
        points: ``(n, d)`` numeric coordinate array ($n \\ge 2$).

    Returns:
        ``(d, d)`` lower-triangular Cholesky factor $L$.
    """
    pts = as_points(points, name="points")
    n, d = pts.shape
    ensure(n >= 2, f"scott_cholesky requires at least 2 points, got {n}")
    factor = n ** (-1.0 / (d + 4.0))
    cov = np.atleast_2d(np.cov(pts, rowvar=False)) * (factor * factor)
    cov = cov + 1e-12 * np.eye(d, dtype=np.float64)
    return np.ascontiguousarray(np.linalg.cholesky(cov), dtype=np.float64)


def silverman_cholesky(points: ArrayLike) -> Points:
    """Compute the Cholesky factor $L$ of Silverman's bandwidth covariance $\\Sigma = L L^\\top$.

    Args:
        points: ``(n, d)`` numeric coordinate array ($n \\ge 2$).

    Returns:
        ``(d, d)`` lower-triangular Cholesky factor $L$.
    """
    pts = as_points(points, name="points")
    n, d = pts.shape
    ensure(n >= 2, f"silverman_cholesky requires at least 2 points, got {n}")
    factor = (n * (d + 2.0) / 4.0) ** (-1.0 / (d + 4.0))
    cov = np.atleast_2d(np.cov(pts, rowvar=False)) * (factor * factor)
    cov = cov + 1e-12 * np.eye(d, dtype=np.float64)
    return np.ascontiguousarray(np.linalg.cholesky(cov), dtype=np.float64)


def _make_radial_kernel(name: KdeKernelName, h: float) -> _RadialKernel:
    if name == "gaussian":
        return Gaussian(bandwidth=h)
    if name == "laplace":
        return Laplace(bandwidth=h)
    if name == "matern32":
        return Matern32(bandwidth=h)
    return ScalarCauchy(bandwidth=h)


def _eval_exact_radial(src: Points, tgt: Points, kernel: KdeKernelName, h: float) -> Distances:
    diff = tgt[:, None, :] - src[None, :, :]
    r = np.linalg.norm(diff, axis=-1) / h
    if kernel == "gaussian":
        return np.exp(-0.5 * (r * r))
    if kernel == "laplace":
        return np.exp(-r)
    if kernel == "matern32":
        s = math.sqrt(3.0) * r
        return (1.0 + s) * np.exp(-s)
    return 1.0 / (1.0 + r * r)


def _resolve_cholesky(pts: Points, bandwidth: BandwidthSpec) -> tuple[Points | None, float]:
    """Return ``(chol, scalar_h)``; ``chol`` is set for full-covariance Gaussian whitening."""
    if isinstance(bandwidth, str):
        ensure(
            bandwidth in ("scott", "silverman"),
            f"bandwidth string must be 'scott' or 'silverman', got {bandwidth!r}",
        )
        chol = scott_cholesky(pts) if bandwidth == "scott" else silverman_cholesky(pts)
        return chol, 1.0
    arr = np.asarray(bandwidth, dtype=np.float64)
    if arr.ndim == 0:
        return None, validate_positive_finite(float(arr), "bandwidth")
    d = pts.shape[1]
    ensure(arr.shape == (d, d), f"bandwidth matrix must have shape {(d, d)}, got {arr.shape}")
    return np.ascontiguousarray(np.linalg.cholesky(arr), dtype=np.float64), 1.0


def _unit_ball_volume(dim: int) -> float:
    return (math.pi ** (0.5 * dim)) / math.gamma(0.5 * dim + 1.0)


def _compact_kernel_integral(kernel: str, dim: int) -> float:
    """Return exact $d$-dimensional integral $\\int_{\\|u\\|_2 \\le 1} K(\\|u\\|_2)\\, du$."""
    v_d = _unit_ball_volume(dim)
    if kernel in ("uniform", "boxcar", "flat"):
        return v_d
    if kernel == "triangular":
        return v_d / (dim + 1.0)
    if kernel == "epanechnikov":
        return 2.0 * v_d / (dim + 2.0)
    if kernel in ("biweight", "quartic"):
        return 8.0 * v_d / ((dim + 2.0) * (dim + 4.0))
    if kernel == "triweight":
        return 48.0 * v_d / ((dim + 2.0) * (dim + 4.0) * (dim + 6.0))
    if kernel == "tricube":
        return 162.0 * v_d / ((dim + 3.0) * (dim + 6.0) * (dim + 9.0))
    # Cosine kernel: d * v_d * \int_0^1 u^{d-1} cos(pi/2 * u) du (machine-exact 16-pt GL).
    return float(dim * v_d * np.sum(_GL_COS_WEIGHTS * (_GL_U_01 ** (dim - 1))))


def _eval_planar_sum(
    src: Points,
    tgt: Points,
    *,
    kernel: _RadialKernel,
    weights: Distances | None,
    theta: float,
    order: Literal[0, 1],
    method: KdeMethodName,
    same_points: bool,
) -> Distances:
    qt_src = QuadTree(src, leaf_size=16)
    use_bh = method == "barnes_hut" or (method == "auto" and len(tgt) * 4 < len(src))
    if use_bh:
        bh_order: Literal[0, 2] = 2 if order == 1 else 0
        q_arg = None if same_points else tgt
        return qt_src.barnes_hut(
            q_arg,
            kernel=kernel,
            weights=weights,
            order=bh_order,
            theta=theta,
            exclude_self=False,
        ).values
    if same_points:
        return dual_kernel_sum(
            qt_src,
            kernel=kernel,
            weights=weights,
            order=order,
            theta=theta,
            exclude_self=False,
        ).values
    qt_tgt = QuadTree(tgt, leaf_size=16)
    return dual_kernel_sum(
        qt_tgt, qt_src, kernel=kernel, weights=weights, order=order, theta=theta
    ).values


def _prepare_weights(weights: ArrayLike | None, n: int) -> tuple[Distances | None, float]:
    if weights is None:
        return None, float(n)
    w_arr = as_float_1d(weights, name="weights", length=n)
    ensure(bool(np.all(w_arr >= 0.0)), "KDE weights must be non-negative")
    total_mass = float(np.sum(w_arr))
    ensure(total_mass > 0.0, "KDE weights must have positive sum")
    return w_arr, total_mass


def _whiten_coords(
    src: Points,
    tgt: Points,
    chol: Points | None,
    h: float,
    same_points: bool,
) -> tuple[Points, Points, float]:
    if chol is None:
        return src, tgt, h ** src.shape[1]
    z_src = np.ascontiguousarray(np.linalg.solve(chol, src.T).T, dtype=np.float64)
    z_tgt = z_src if same_points else np.ascontiguousarray(np.linalg.solve(chol, tgt.T).T)
    return z_src, z_tgt, float(np.prod(np.diag(chol)))


def _eval_raw_kde(
    z_src: Points,
    z_tgt: Points,
    *,
    kernel: KdeKernelName,
    h: float,
    weights: Distances | None,
    theta: float,
    order: Literal[0, 1],
    method: KdeMethodName,
    same_points: bool,
) -> Distances:
    if z_src.shape[1] == 2 and method != "exact":
        return _eval_planar_sum(
            z_src,
            z_tgt,
            kernel=_make_radial_kernel(kernel, h),
            weights=weights,
            theta=theta,
            order=order,
            method=method,
            same_points=same_points,
        )
    kmat = _eval_exact_radial(z_src, z_tgt, kernel, h)
    return kmat.sum(axis=1) if weights is None else (kmat @ weights)


def kde(
    sources: ArrayLike,
    targets: ArrayLike | None = None,
    *,
    bandwidth: BandwidthSpec = "scott",
    kernel: KdeKernelName = "gaussian",
    weights: ArrayLike | None = None,
    theta: float = 0.35,
    order: Literal[0, 1] = 1,
    method: KdeMethodName = "auto",
    normalize: bool = True,
) -> Distances:
    """Evaluate a kernel density estimate on planar or higher-dimensional point clouds.

    For planar clouds ($d = 2$), this function accelerates Gaussian, Laplace, Matérn 3/2,
    and Cauchy densities via dual-tree Taylor FMM
    ([dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum])
    or [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut], automatically
    whitening full-covariance bandwidth matrices (such as Scott's or Silverman's rule)
    onto the isotropic unit-bandwidth Gaussian kernel. For compactly supported kernels
    (``"uniform"`` / ``"boxcar"`` / ``"flat"``, ``"triangular"``, ``"epanechnikov"``,
    ``"biweight"`` / ``"quartic"``, ``"triweight"``, ``"tricube"``, and ``"cosine"``),
    it evaluates exact sums in arbitrary ambient dimension via
    [KdTree.radius_kernel_sum][spatial_trees.kdtree.KdTree.radius_kernel_sum].

    Args:
        sources: ``(n, d)`` reference sample coordinates.
        targets: Optional ``(m, d)`` evaluation coordinates (defaults to ``sources``).
        bandwidth: Positive scalar width, ``"scott"``, ``"silverman"``, or ``(d, d)``
            positive-definite covariance matrix (covariance modes require ``kernel="gaussian"``).
        kernel: Radial kernel family (smooth ``"gaussian"``, ``"laplace"``, ``"matern32"``,
            ``"cauchy"``, or compact ``"uniform"``, ``"boxcar"``, ``"flat"``,
            ``"triangular"``, ``"epanechnikov"``, ``"biweight"``, ``"quartic"``,
            ``"triweight"``, ``"tricube"``, ``"cosine"``).
        weights: Optional non-negative ``(n,)`` sample weights summing to the total mass.
        theta: Opening angle $\\theta > 0$ controlling FMM / Barnes–Hut accuracy.
        order: Taylor expansion order for dual-tree FMM (``0`` or ``1``).
        method: Evaluation backend (``"auto"``, ``"fmm"``, ``"barnes_hut"``, or ``"exact"``).
        normalize: When ``True``, divides by the analytic kernel integral and total weight
            (for Cauchy, which has infinite planar integral, divides by total weight only).

    Returns:
        ``(m,)`` evaluated density values at ``targets``.
    """
    validate_choice(kernel, KdeKernelName, "kernel")
    validate_choice(method, KdeMethodName, "method")
    src = as_points(sources, name="sources")
    n, d = src.shape
    same_points = targets is None
    tgt = src if same_points else as_points(targets, name="targets", dim=d)
    if n == 0 or len(tgt) == 0:
        return np.zeros(len(tgt), dtype=np.float64)

    w_arr, total_mass = _prepare_weights(weights, n)
    chol, h = _resolve_cholesky(src, bandwidth)
    if kernel in _COMPACT_KDE_KERNELS:
        ensure(chol is None, f"{kernel} kernel requires a scalar positive bandwidth")
        ck: CompactKernelName = kernel  # pyrefly: ignore[bad-assignment]
        raw = KdTree(src, leaf_size=16).radius_kernel_sum(tgt, radius=h, kernel=ck, weights=w_arr)
        denom = total_mass * _compact_kernel_integral(kernel, d) * (h**d) if normalize else 1.0
        return np.ascontiguousarray(raw / denom, dtype=np.float64)

    ensure(chol is None or kernel == "gaussian", "full-covariance bandwidth requires gaussian")
    z_src, z_tgt, det_l = _whiten_coords(src, tgt, chol, h, same_points)
    raw = _eval_raw_kde(
        z_src,
        z_tgt,
        kernel=kernel,
        h=h,
        weights=w_arr,
        theta=theta,
        order=order,
        method=method,
        same_points=same_points,
    )
    if not normalize:
        return np.ascontiguousarray(raw, dtype=np.float64)
    return np.ascontiguousarray(raw / _kernel_norm(kernel, d, total_mass, det_l), dtype=np.float64)


def _kernel_norm(kernel: KdeKernelName, dim: int, mass: float, det_scale: float) -> float:
    if kernel == "gaussian":
        return mass * ((2.0 * math.pi) ** (0.5 * dim)) * det_scale
    if kernel == "laplace" and dim == 2:
        return mass * (2.0 * math.pi) * det_scale
    if kernel == "matern32" and dim == 2:
        return mass * (2.0 * math.pi) * det_scale
    return mass


def nadaraya_watson(
    sources: ArrayLike,
    values: ArrayLike,
    targets: ArrayLike | None = None,
    *,
    bandwidth: float = 1.0,
    kernel: KdeKernelName = "gaussian",
    theta: float = 0.35,
    order: Literal[0, 1] = 1,
) -> Distances:
    """Evaluate the Nadaraya–Watson kernel regression smoother via fast kernel summation.

    This function shifts response values strictly positive before invoking two fast kernel
    sums so quadtree centroid approximations remain immune to signed-weight cancellation,
    then shifts the ratio back exactly.

    Args:
        sources: ``(n, d)`` regressor coordinates.
        values: ``(n,)`` scalar response values.
        targets: Optional ``(m, d)`` prediction coordinates (defaults to ``sources``).
        bandwidth: Positive radial bandwidth $h > 0$.
        kernel: Radial kernel family (smooth or compactly supported).
        theta: Opening angle $\\theta > 0$ controlling FMM accuracy.
        order: Taylor expansion order (``0`` or ``1``).

    Returns:
        ``(m,)`` smoothed predictions $\\hat{f}(t)$ at ``targets``.
    """
    src = as_points(sources, name="sources")
    y = as_float_1d(values, name="values", length=len(src))
    if len(src) == 0:
        return np.zeros(0, dtype=np.float64)
    shift = float(np.min(y)) - 1.0
    y_pos = np.ascontiguousarray(y - shift, dtype=np.float64)
    num = kde(
        src,
        targets,
        bandwidth=bandwidth,
        kernel=kernel,
        weights=y_pos,
        theta=theta,
        order=order,
        normalize=False,
    )
    den = kde(
        src, targets, bandwidth=bandwidth, kernel=kernel, theta=theta, order=order, normalize=False
    )
    return np.ascontiguousarray(num / np.maximum(den, 1e-300) + shift, dtype=np.float64)
