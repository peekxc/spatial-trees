"""Contains mean-shift mode seeking and clustering (smooth, flat-ball, blurring, bin-seeded)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .dual_tree import dual_kernel_sum
from .kde import BandwidthSpec, scott_cholesky, silverman_cholesky
from .kdtree import KdTree
from .quadtree import Gaussian, Laplace, Matern32, QuadTree, ScalarCauchy
from .types import CompactKernelName, Distances, Indices, Points, as_points, validate_choice
from .utility import ensure, validate_positive_finite

type MeanShiftKernel = Literal[
    "gaussian",
    "laplace",
    "matern32",
    "cauchy",
    "flat",
    "uniform",
    "boxcar",
    "triangular",
    "epanechnikov",
    "biweight",
    "quartic",
    "triweight",
    "tricube",
    "cosine",
]
type _RadialKernel = Gaussian | Laplace | Matern32 | ScalarCauchy

_COMPACT_MS_KERNELS = frozenset(
    {
        "flat",
        "uniform",
        "boxcar",
        "triangular",
        "epanechnikov",
        "biweight",
        "quartic",
        "triweight",
        "tricube",
        "cosine",
    }
)


@dataclass(frozen=True)
class MeanShiftResult:
    """Output of iterative mean-shift mode seeking and basin clustering.

    Attributes:
        shifted: ``(m, d)`` final converged positions of the seeded trajectories.
        modes: ``(k, d)`` merged unique mode coordinates discovered by the flow.
        labels: ``(n,)`` zero-based cluster assignment for every input data point.
        n_iter: Number of mean-shift iterations executed.
        history: Optional tuple of ``(m, d)`` trajectory snapshots from $t = 0$ to convergence.
    """

    shifted: Points
    modes: Points
    labels: Indices
    n_iter: int
    history: tuple[Points, ...] | None = None

    @property
    def n_modes(self) -> int:
        """Return the number of distinct modes discovered."""
        return int(self.modes.shape[0])


def _make_kernel(name: MeanShiftKernel, h: float) -> _RadialKernel:
    if name == "gaussian":
        return Gaussian(bandwidth=h)
    if name == "laplace":
        return Laplace(bandwidth=h)
    if name == "matern32":
        return Matern32(bandwidth=h)
    return ScalarCauchy(bandwidth=h)


def _expand_component(
    kd: KdTree,
    shifted: Points,
    radius: float,
    seed: int,
    comp: Indices,
    cid: int,
) -> None:
    rg = kd.query_radius(shifted[seed : seed + 1], radius=radius)
    nbrs = rg.indices
    r_max = float(rg.data.max()) if len(rg.data) > 0 else 0.0
    # Triangle-inequality fast path: if no point lies in (radius, radius + r_max],
    # the closed ball B(seed, radius) is provably an isolated connected component.
    if int(kd.count_radius(shifted[seed : seed + 1], radius=radius + r_max)[0]) == len(nbrs):
        comp[nbrs] = cid
        return
    comp[nbrs] = cid
    frontier = [int(i) for i in nbrs if int(i) != seed]
    while frontier:
        batch = np.asarray(frontier, dtype=np.int64)
        rg_b = kd.query_radius(shifted[batch], radius=radius)
        unseen = rg_b.indices[comp[rg_b.indices] < 0]
        if len(unseen) == 0:
            break
        uniq = np.unique(unseen)
        comp[uniq] = cid
        frontier = uniq.tolist()


def _merge_modes(shifted: Points, radius: float) -> tuple[Points, Indices]:
    n = len(shifted)
    if n == 0:
        return np.zeros((0, shifted.shape[1]), dtype=np.float64), np.zeros(0, dtype=np.int64)
    kd = KdTree(shifted, leaf_size=16)
    comp = np.full(n, -1, dtype=np.int64)
    cid = 0
    for start in range(n):
        if comp[start] >= 0:
            continue
        _expand_component(kd, shifted, radius, start, comp, cid)
        cid += 1
    counts = np.bincount(comp, minlength=cid).astype(np.float64)
    modes = np.zeros((cid, shifted.shape[1]), dtype=np.float64)
    np.add.at(modes, comp, shifted)
    modes /= counts[:, None]
    return np.ascontiguousarray(modes, dtype=np.float64), comp


def _grid_seeds(pts: Points, cell_size: float, min_bin_freq: int = 1) -> Points:
    bins, counts = np.unique(np.floor(pts / cell_size).astype(np.int64), axis=0, return_counts=True)
    keep = counts >= min_bin_freq
    selected = bins[keep] if np.any(keep) else bins[counts == counts.max()]
    return np.ascontiguousarray((selected + 0.5) * cell_size, dtype=np.float64)


def _planar_smooth_step(
    qt_ref: QuadTree,
    z_ref: Points,
    z_cur: Points,
    *,
    kern: _RadialKernel,
    theta: float,
    order: Literal[0, 1],
    use_bh: bool,
) -> Points:
    ones = np.ones(len(z_ref), dtype=np.float64)
    wx = np.ascontiguousarray(z_ref[:, 0], dtype=np.float64)
    wy = np.ascontiguousarray(z_ref[:, 1], dtype=np.float64)
    if use_bh:
        bh_ord: Literal[0, 2] = 2 if order == 1 else 0
        den = qt_ref.barnes_hut(z_cur, kernel=kern, weights=ones, order=bh_ord, theta=theta).values
        nx = qt_ref.barnes_hut(z_cur, kernel=kern, weights=wx, order=bh_ord, theta=theta).values
        ny = qt_ref.barnes_hut(z_cur, kernel=kern, weights=wy, order=bh_ord, theta=theta).values
    else:
        qt_q = QuadTree(z_cur, leaf_size=16)
        den = dual_kernel_sum(
            qt_q, qt_ref, kernel=kern, weights=ones, order=order, theta=theta
        ).values
        nx = dual_kernel_sum(qt_q, qt_ref, kernel=kern, weights=wx, order=order, theta=theta).values
        ny = dual_kernel_sum(qt_q, qt_ref, kernel=kern, weights=wy, order=order, theta=theta).values
    den = np.maximum(den, 1e-300)
    return np.ascontiguousarray(np.column_stack([nx / den, ny / den]), dtype=np.float64)


def _exact_smooth_step(ref: Points, cur: Points, kernel: MeanShiftKernel, h: float) -> Points:
    diff = cur[:, None, :] - ref[None, :, :]
    r = np.linalg.norm(diff, axis=-1) / h
    if kernel == "gaussian":
        w = np.exp(-0.5 * (r * r))
    elif kernel == "laplace":
        w = np.exp(-r)
    elif kernel == "matern32":
        s = np.sqrt(3.0) * r
        w = (1.0 + s) * np.exp(-s)
    else:
        w = 1.0 / (1.0 + r * r)
    den = np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
    return np.ascontiguousarray((w @ ref) / den, dtype=np.float64)


def _resolve_ms_bandwidth(pts: Points, bandwidth: BandwidthSpec) -> tuple[Points | None, float]:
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


def _advance_flow(
    cur: Points,
    nxt: Points,
    active: Indices,
    norms: Distances,
    tol: float,
    blur: bool,
) -> tuple[Points, Indices, float]:
    if blur:
        return nxt, active, float(norms.max())
    cur[active] = nxt
    remaining = active[norms >= tol]
    delta = 0.0 if len(remaining) == 0 else float(norms.max())
    return cur, remaining, delta


def _run_compact_flow(
    pts: Points,
    init: Points,
    *,
    h: float,
    kernel: CompactKernelName,
    blur: bool,
    max_iter: int,
    tol: float,
    return_history: bool,
) -> tuple[Points, int, list[Points] | None]:
    kd = KdTree(init if blur else pts, leaf_size=16)
    cur = init.copy()
    active = np.arange(len(init), dtype=np.int64)
    hist: list[Points] | None = [cur.copy()] if return_history else None
    n_iter = 0
    for step_idx in range(1, max_iter + 1):
        if blur and step_idx > 1:
            kd = KdTree(cur, leaf_size=16)
        sub = cur if blur else np.ascontiguousarray(cur[active], dtype=np.float64)
        nxt, _ = kd.radius_means(sub, radius=h, kernel=kernel)
        norms = np.linalg.norm(nxt - sub, axis=1)
        cur, active, delta = _advance_flow(cur, nxt, active, norms, tol, blur)
        n_iter = step_idx
        if hist is not None:
            hist.append(cur.copy())
        if delta < tol:
            break
    return cur, n_iter, hist


def _unwhiten(z: Points, offset: Distances, chol: Points | None) -> Points:
    raw = z + offset
    return np.ascontiguousarray(raw @ chol.T if chol is not None else raw, dtype=np.float64)


def _step_norms(z_nxt: Points, z_cur: Points, chol: Points | None) -> Distances:
    diff = (z_nxt - z_cur) @ chol.T if chol is not None else (z_nxt - z_cur)
    return np.linalg.norm(diff, axis=1)


def _smooth_step_once(
    qt_ref: QuadTree | None,
    z_ref: Points,
    z_cur: Points,
    *,
    kern: _RadialKernel,
    kernel: MeanShiftKernel,
    h: float,
    theta: float,
    order: Literal[0, 1],
    use_bh: bool,
) -> Points:
    if qt_ref is not None:
        return _planar_smooth_step(
            qt_ref, z_ref, z_cur, kern=kern, theta=theta, order=order, use_bh=use_bh
        )
    return _exact_smooth_step(z_ref, z_cur, kernel, h)


def _refresh_smooth_ref(
    z_ref: Points,
    qt_ref: QuadTree | None,
    z_cur: Points,
    planar: bool,
    blur: bool,
    step_idx: int,
) -> tuple[Points, QuadTree | None]:
    if blur and step_idx > 1:
        return z_cur, QuadTree(z_cur, leaf_size=16) if planar else None
    return z_ref, qt_ref


def _run_smooth_flow(
    z_ref_in: Points,
    z_init: Points,
    *,
    chol: Points | None,
    offset: Distances,
    h: float,
    kernel: MeanShiftKernel,
    blur: bool,
    max_iter: int,
    tol: float,
    theta: float,
    order: Literal[0, 1],
    return_history: bool,
) -> tuple[Points, int, list[Points] | None]:
    planar = z_ref_in.shape[1] == 2
    z_ref = z_init.copy() if blur else z_ref_in
    z_cur = z_init.copy()
    kern = _make_kernel(kernel, h)
    qt_ref = QuadTree(z_ref, leaf_size=16) if planar else None
    active = np.arange(len(z_init), dtype=np.int64)
    hist: list[Points] | None = [_unwhiten(z_cur, offset, chol)] if return_history else None
    n_iter = 0
    for step_idx in range(1, max_iter + 1):
        z_ref, qt_ref = _refresh_smooth_ref(z_ref, qt_ref, z_cur, planar, blur, step_idx)
        sub = z_cur if blur else np.ascontiguousarray(z_cur[active], dtype=np.float64)
        use_bh = (not blur) and (len(active) * 4 < len(z_ref))
        z_nxt = _smooth_step_once(
            qt_ref,
            z_ref,
            sub,
            kern=kern,
            kernel=kernel,
            h=h,
            theta=theta,
            order=order,
            use_bh=use_bh,
        )
        norms = _step_norms(z_nxt, sub, chol)
        z_cur, active, delta = _advance_flow(z_cur, z_nxt, active, norms, tol, blur)
        n_iter = step_idx
        if hist is not None:
            hist.append(_unwhiten(z_cur, offset, chol))
        if delta < tol:
            break
    return _unwhiten(z_cur, offset, chol), n_iter, hist


def _select_seeds(
    pts: Points,
    eff_scale: float,
    seeds: ArrayLike | None,
    bin_seeding: bool,
    min_bin_freq: int,
) -> tuple[Points, bool]:
    if seeds is not None:
        return as_points(seeds, name="seeds", dim=pts.shape[1]), True
    if bin_seeding:
        return _grid_seeds(pts, eff_scale, min_bin_freq=min_bin_freq), True
    return pts, False


def _prepare_whitened(
    pts: Points,
    init: Points,
    chol: Points | None,
) -> tuple[Points, Points, Distances]:
    z_ref_raw = np.linalg.solve(chol, pts.T).T if chol is not None else pts
    z_init_raw = np.linalg.solve(chol, init.T).T if chol is not None else init
    offset = np.minimum(z_ref_raw.min(axis=0), z_init_raw.min(axis=0)) - 1.0
    z_ref = np.ascontiguousarray(z_ref_raw - offset, dtype=np.float64)
    z_init = np.ascontiguousarray(z_init_raw - offset, dtype=np.float64)
    return z_ref, z_init, offset


def _resolve_merge_radius(merge_radius: float | None, default_r: float) -> float:
    if merge_radius is None:
        return default_r
    return validate_positive_finite(merge_radius, "merge_radius")


def mean_shift(
    data: ArrayLike,
    *,
    bandwidth: BandwidthSpec = "scott",
    kernel: MeanShiftKernel = "gaussian",
    blur: bool = False,
    seeds: ArrayLike | None = None,
    bin_seeding: bool = False,
    min_bin_freq: int = 1,
    max_iter: int = 40,
    tol: float = 1e-3,
    merge_radius: float | None = None,
    theta: float = 0.35,
    order: Literal[0, 1] = 1,
    return_history: bool = False,
) -> MeanShiftResult:
    """Run mean-shift mode seeking and basin-of-attraction clustering.

    This function climbs the estimated kernel density surface via fixed-point gradient
    ascent (Fukunaga & Hostetler, 1975; Cheng, 1995; Comaniciu & Meer, 2002), supporting
    smooth Gaussian and heavy-tailed radial kernels (accelerated in 2D by dual-tree Taylor
    FMM or Barnes–Hut), compactly supported kernels via zero-allocation
    [KdTree.radius_means][spatial_trees.kdtree.KdTree.radius_means] in arbitrary dimension
    (``"flat"`` / ``"uniform"`` / ``"boxcar"``, ``"triangular"``, ``"epanechnikov"``,
    ``"biweight"`` / ``"quartic"``, ``"triweight"``, ``"tricube"``, and ``"cosine"``),
    blurring mean-shift (``blur=True``), and grid-bin seeding (``bin_seeding=True``).

    Args:
        data: ``(n, d)`` numeric point coordinates.
        bandwidth: Positive scalar width, ``"scott"``, ``"silverman"``, or ``(d, d)``
            covariance matrix (covariance modes require ``kernel="gaussian"``).
        kernel: Weight kernel family (smooth ``"gaussian"``, ``"laplace"``, ``"matern32"``,
            ``"cauchy"``, or compact ``"flat"``, ``"uniform"``, ``"boxcar"``,
            ``"triangular"``, ``"epanechnikov"``, ``"biweight"``, ``"quartic"``,
            ``"triweight"``, ``"tricube"``, ``"cosine"``).
        blur: When ``True``, updates the reference distribution to the shifted points at
            every iteration (blurring mean-shift).
        seeds: Optional ``(m, d)`` custom starting locations (cannot combine with
            ``bin_seeding=True`` or ``blur=True``).
        bin_seeding: When ``True``, seeds only occupied grid cells of width ``bandwidth``
            and assigns all input points to the nearest discovered mode.
        min_bin_freq: Minimum number of points required in a grid cell to keep its center
            as a seed when ``bin_seeding=True`` (defaults to ``1``).
        max_iter: Maximum number of fixed-point iterations.
        tol: Convergence threshold on maximum Euclidean step length.
        merge_radius: Distance threshold for merging converged endpoints into unique modes
            (defaults to ``0.5 * h`` for smooth kernels and ``h`` for compact kernels).
        theta: Opening angle $\\theta > 0$ for planar FMM / Barnes–Hut acceleration.
        order: Taylor expansion order for dual-tree FMM (``0`` or ``1``).
        return_history: When ``True``, records every intermediate trajectory snapshot.

    Returns:
        [MeanShiftResult][spatial_trees.meanshift.MeanShiftResult] with modes, labels, and
        optional trajectory history.
    """
    validate_choice(kernel, MeanShiftKernel, "kernel")
    pts = as_points(data, name="data")
    n, d = pts.shape
    ensure(max_iter >= 1, f"max_iter must be >= 1, got {max_iter}")
    ensure(tol >= 0.0, f"tol must be non-negative, got {tol}")
    ensure(min_bin_freq >= 1, f"min_bin_freq must be >= 1, got {min_bin_freq}")
    ensure(not (seeds is not None and bin_seeding), "specify either seeds or bin_seeding, not both")
    ensure(not (blur and (seeds is not None or bin_seeding)), "blur=True requires all points")
    if n == 0:
        empty_p = np.zeros((0, d), dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int64)
        return MeanShiftResult(empty_p, empty_p, empty_i, 0, () if return_history else None)

    chol, h = _resolve_ms_bandwidth(pts, bandwidth)
    eff_scale = float(np.mean(np.diag(chol))) if chol is not None else h
    init, seeded_subset = _select_seeds(pts, eff_scale, seeds, bin_seeding, min_bin_freq)

    if kernel in _COMPACT_MS_KERNELS:
        ensure(chol is None, f"{kernel} kernel requires a scalar positive bandwidth")
        ck: CompactKernelName = kernel  # pyrefly: ignore[bad-assignment]
        shifted, n_iter, hist = _run_compact_flow(
            pts,
            init,
            h=h,
            kernel=ck,
            blur=blur,
            max_iter=max_iter,
            tol=tol,
            return_history=return_history,
        )
        m_rad = _resolve_merge_radius(merge_radius, h)
    else:
        ensure(chol is None or kernel == "gaussian", "covariance bandwidth requires gaussian")
        z_ref, z_init, offset = _prepare_whitened(pts, init, chol)
        shifted, n_iter, hist = _run_smooth_flow(
            z_ref,
            z_init,
            chol=chol,
            offset=offset,
            h=h,
            kernel=kernel,
            blur=blur,
            max_iter=max_iter,
            tol=tol,
            theta=theta,
            order=order,
            return_history=return_history,
        )
        m_rad = _resolve_merge_radius(merge_radius, 0.5 * eff_scale)

    modes, seed_labels = _merge_modes(shifted, radius=m_rad)
    labels = KdTree(modes).query_knn(pts, k=1).indices[:, 0] if seeded_subset else seed_labels
    hist_out = tuple(hist) if hist is not None else None
    return MeanShiftResult(shifted, modes, labels, n_iter, hist_out)
