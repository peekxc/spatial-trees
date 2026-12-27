"""Generate verified JSON benchmark snapshots for all `docs/applications/` guides.

Produces `benchmarks/results/applications.json`, rendered by the six application pages
in `docs/applications/`. Run via the standalone `just` recipe:

    just bench-data apps
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Force single-threaded execution for deterministic, apples-to-apples CPU timings.
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from scipy.sparse import csr_array  # noqa: E402
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path  # noqa: E402
from scipy.spatial import Delaunay, cKDTree  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from spatial_trees import (  # noqa: E402
    Gaussian,
    InverseDistance,
    MutualReachability,
    QuadTree,
    SpatialBTree,
    SplitTree,
    dual_kernel_sum,
    greedy_permutation,
    mean_shift,
    mst,
    t_spanner,
    union_area_2d,
    union_perimeter_2d,
)

RESULTS_PATH = Path("benchmarks/results/applications.json")


def _median_ms(
    fn: Callable[..., object],
    *args: Any,
    reps: int = 5,
    warmup: int = 1,
    **kwargs: Any,
) -> float:
    for _ in range(warmup):
        fn(*args, **kwargs)
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(samples)), 3)


def _rel_l2(approx: np.ndarray, exact: np.ndarray) -> float:
    denom = float(np.linalg.norm(exact))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(approx - exact) / denom)


# ---------------------------------------------------------------------------
# 1. Force-Directed Graph Layout vs. networkx.spring_layout
# ---------------------------------------------------------------------------


def _fr_barnes_hut(
    pos0: np.ndarray,
    edges: np.ndarray,
    *,
    iterations: int = 50,
    theta: float = 0.8,
    order: int = 0,
) -> np.ndarray:
    pos = np.array(pos0, dtype=np.float64, copy=True)
    u, v = edges[:, 0], edges[:, 1]
    k = 1.0 / math.sqrt(len(pos))
    temp = float(np.max(pos.max(axis=0) - pos.min(axis=0))) * 0.1
    dt = temp / (iterations + 1)
    kern = InverseDistance(eps=1e-4)
    for _ in range(iterations):
        qt = QuadTree(pos, leaf_size=8)
        disp = (k * k) * qt.barnes_hut(
            kernel=kern,
            order=order,
            theta=theta,
            exclude_self=True,
        ).values
        diff = pos[u] - pos[v]
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        attr = diff * (dist / k)
        np.add.at(disp, u, -attr)
        np.add.at(disp, v, attr)
        norm = np.maximum(np.linalg.norm(disp, axis=1, keepdims=True), 1e-12)
        pos += (disp / norm) * np.minimum(norm, temp)
        temp -= dt
    return pos


def bench_force_directed() -> list[dict[str, Any]]:
    import networkx as nx

    rows: list[dict[str, Any]] = []
    for n in (100, 300, 600, 1000, 2000, 4000):
        g = nx.barabasi_albert_graph(n, 3, seed=42)
        edges = np.asarray(list(g.edges()), dtype=np.int64)
        rng = np.random.default_rng(42)
        pos0 = rng.uniform(0.0, 1.0, size=(n, 2))
        pos_dict = {i: pos0[i] for i in range(n)}
        reps = 3 if n <= 1000 else 1
        t_bh0 = _median_ms(_fr_barnes_hut, pos0, edges, order=0, reps=reps, warmup=1)
        t_bh2 = _median_ms(_fr_barnes_hut, pos0, edges, order=2, reps=reps, warmup=1)
        nx_reps = 3 if n <= 600 else 1
        t_nx = _median_ms(
            nx.spring_layout,
            g,
            pos=pos_dict,
            iterations=50,
            method="force",
            seed=42,
            reps=nx_reps,
            warmup=1 if n <= 1000 else 0,
        )
        rows.append(
            {
                "n": n,
                "edges": int(len(edges)),
                "bh0_ms": t_bh0,
                "bh2_ms": t_bh2,
                "nx_force_ms": t_nx,
            }
        )
        print(f"  [fdl] n={n:4d}: bh0={t_bh0:6.1f} ms | bh2={t_bh2:6.1f} ms | nx={t_nx:8.1f} ms")
    return rows


# ---------------------------------------------------------------------------
# 2. HDBSCAN / Robust Single Linkage vs. sklearn.cluster.HDBSCAN & dense SciPy
# ---------------------------------------------------------------------------


def _hdbscan_eom(
    edges: np.ndarray,
    weights: np.ndarray,
    n: int,
    min_cluster_size: int = 15,
) -> np.ndarray:
    """Condensed cluster tree + excess-of-mass extraction over sorted MST edges."""
    parent = np.arange(n, dtype=np.int64)
    size = np.ones(n, dtype=np.int64)
    members: list[list[int]] = [[i] for i in range(n)]
    # Build single-linkage binary tree (n - 1 internal nodes indexed n..2n-2).
    children = np.full((2 * n - 1, 2), -1, dtype=np.int64)
    node_size = np.ones(2 * n - 1, dtype=np.int64)
    node_lam = np.zeros(2 * n - 1, dtype=np.float64)
    root_of = np.arange(n, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for step in range(n - 1):
        u, v = int(edges[step, 0]), int(edges[step, 1])
        ru, rv = _find(u), _find(v)
        w = float(weights[step])
        nid = n + step
        children[nid, 0] = root_of[ru]
        children[nid, 1] = root_of[rv]
        node_size[nid] = size[ru] + size[rv]
        node_lam[nid] = 1.0 / max(w, 1e-12)
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        size[ru] += size[rv]
        root_of[ru] = nid

    # Condense top-down from root 2*n - 2.
    root = 2 * n - 2
    if n < min_cluster_size:
        return np.full(n, -1, dtype=np.int64)

    next_cid = 0
    cluster_birth: dict[int, float] = {0: 0.0}
    cluster_stab: dict[int, float] = {0: 0.0}
    cluster_children: dict[int, list[int]] = {0: []}
    cluster_points: dict[int, list[int]] = {0: []}

    def _collect_leaves(nid: int) -> list[int]:
        out: list[int] = []
        stack = [nid]
        while stack:
            cur = stack.pop()
            if cur < n:
                out.append(cur)
            else:
                stack.append(int(children[cur, 0]))
                stack.append(int(children[cur, 1]))
        return out

    stack: list[tuple[int, int]] = [(root, 0)]
    while stack:
        nid, cid = stack.pop()
        if nid < n:
            cluster_points[cid].append(nid)
            continue
        left, right = int(children[nid, 0]), int(children[nid, 1])
        lam = float(node_lam[nid])
        l_big = int(node_size[left]) >= min_cluster_size
        r_big = int(node_size[right]) >= min_cluster_size
        if l_big and r_big:
            for ch in (left, right):
                next_cid += 1
                cluster_birth[next_cid] = lam
                cluster_stab[next_cid] = 0.0
                cluster_children[next_cid] = []
                cluster_points[next_cid] = []
                cluster_children[cid].append(next_cid)
                stack.append((ch, next_cid))
        elif l_big:
            pts_fall = _collect_leaves(right)
            cluster_stab[cid] += len(pts_fall) * max(lam - cluster_birth[cid], 0.0)
            stack.append((left, cid))
        elif r_big:
            pts_fall = _collect_leaves(left)
            cluster_stab[cid] += len(pts_fall) * max(lam - cluster_birth[cid], 0.0)
            stack.append((right, cid))
        else:
            pts_fall = _collect_leaves(nid)
            cluster_stab[cid] += len(pts_fall) * max(lam - cluster_birth[cid], 0.0)
            cluster_points[cid].extend(pts_fall)

    # Excess-of-mass bottom-up selection (root 0 cannot be sole cluster unless no splits).
    selected: dict[int, bool] = {c: len(cluster_children[c]) == 0 for c in range(next_cid + 1)}
    subtree_stab = dict(cluster_stab)
    for c in range(next_cid, 0, -1):
        ch = cluster_children[c]
        if ch:
            child_sum = sum(subtree_stab[k] for k in ch)
            if subtree_stab[c] >= child_sum:
                selected[c] = True
                # Deselect descendants
                des = list(ch)
                while des:
                    d_c = des.pop()
                    selected[d_c] = False
                    des.extend(cluster_children[d_c])
            else:
                selected[c] = False
                subtree_stab[c] = child_sum
    selected[0] = next_cid == 0

    labels = np.full(n, -1, dtype=np.int64)
    lbl = 0
    for c in range(next_cid + 1):
        if not selected[c]:
            continue
        # Collect all points in c and its descendant condensed clusters.
        c_stack = [c]
        while c_stack:
            cur_c = c_stack.pop()
            for pt in cluster_points[cur_c]:
                labels[pt] = lbl
            c_stack.extend(cluster_children[cur_c])
        lbl += 1
    del members
    return labels


def _dense_scipy_mr_mst(pts: np.ndarray, k: int) -> float:
    dmat = squareform(pdist(pts, metric="euclidean"))
    core = np.partition(dmat, k - 1, axis=1)[:, k - 1]
    mr = np.maximum(dmat, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(mr, 0.0)
    t = minimum_spanning_tree(mr)
    return float(t.sum())


def _run_st_hdbscan(pts: np.ndarray, k: int, min_cs: int) -> np.ndarray:
    res = mst(pts, metric=MutualReachability(k=k))
    return _hdbscan_eom(res.edges, res.weights, len(pts), min_cluster_size=min_cs)


def _run_sk_hdbscan(pts: np.ndarray, k: int, min_cs: int) -> object:
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(
        min_cluster_size=min_cs,
        min_samples=k - 1,
        algorithm="kd_tree",
        copy=True,
        n_jobs=1,
    ).fit(pts)


def bench_hdbscan() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    k = 6
    min_cs = 15
    for n in (500, 1000, 2000, 4000, 8000):
        rng = np.random.default_rng(17)
        centers = rng.uniform(-8.0, 8.0, size=(8, 2))
        n_cl = int(0.9 * n)
        n_bg = n - n_cl
        lab = rng.integers(0, len(centers), size=n_cl)
        pts = np.vstack(
            [
                centers[lab] + rng.normal(0.0, 0.55, size=(n_cl, 2)),
                rng.uniform(-11.0, 11.0, size=(n_bg, 2)),
            ]
        )
        pts = np.ascontiguousarray(pts, dtype=np.float64)

        res_st = mst(pts, metric=MutualReachability(k=k))
        if n <= 2000:
            w_ref = _dense_scipy_mr_mst(pts, k)
            assert abs(res_st.total_weight - w_ref) / max(w_ref, 1e-12) < 1e-10

        reps = 5 if n <= 2000 else 3
        t_st_mst = _median_ms(mst, pts, metric=MutualReachability(k=k), reps=reps, warmup=1)
        t_st_full = _median_ms(_run_st_hdbscan, pts, k, min_cs, reps=reps, warmup=1)
        t_sk = _median_ms(_run_sk_hdbscan, pts, k, min_cs, reps=reps, warmup=1)
        t_scipy: float | None = None
        if n <= 4000:
            t_scipy = _median_ms(_dense_scipy_mr_mst, pts, k, reps=3 if n <= 2000 else 1, warmup=1)
        rows.append(
            {
                "n": n,
                "st_mst_ms": t_st_mst,
                "st_full_ms": t_st_full,
                "sklearn_ms": t_sk,
                "scipy_dense_ms": t_scipy,
            }
        )
        sp_s = f"{t_scipy:7.2f}" if t_scipy is not None else "      —"
        print(
            f"  [hdbscan] n={n:4d}: st_mst={t_st_mst:6.2f} | st_full={t_st_full:6.2f} | "
            f"sklearn={t_sk:6.2f} | scipy_dense={sp_s} ms"
        )
    return rows


# ---------------------------------------------------------------------------
# 3. 2D KDE vs. scipy.stats.gaussian_kde & sklearn.neighbors.KernelDensity,
#    and Mean-Shift vs. sklearn.cluster.MeanShift
# ---------------------------------------------------------------------------


def _eval_kde_fmm(pts: np.ndarray, chol: np.ndarray, norm_const: float, order: int) -> np.ndarray:
    z = np.ascontiguousarray(np.linalg.solve(chol, pts.T).T, dtype=np.float64)
    qt = QuadTree(z, leaf_size=16)
    vals = dual_kernel_sum(qt, kernel=Gaussian(bandwidth=1.0), order=order, theta=0.35).values
    return vals * norm_const


def _eval_kde_bh2(pts: np.ndarray, chol: np.ndarray, norm_const: float) -> np.ndarray:
    z = np.ascontiguousarray(np.linalg.solve(chol, pts.T).T, dtype=np.float64)
    qt = QuadTree(z, leaf_size=16)
    vals = qt.barnes_hut(kernel=Gaussian(bandwidth=1.0), order=2, theta=0.35).values
    return vals * norm_const


def _eval_kde_scipy(pts: np.ndarray) -> np.ndarray:
    return gaussian_kde(pts.T, bw_method="scott")(pts.T)


def _eval_kde_sklearn(pts: np.ndarray, chol: np.ndarray, det_l: float) -> np.ndarray:
    from sklearn.neighbors import KernelDensity

    z = np.ascontiguousarray(np.linalg.solve(chol, pts.T).T, dtype=np.float64)
    kde = KernelDensity(kernel="gaussian", bandwidth=1.0, rtol=1e-2).fit(z)
    return np.exp(kde.score_samples(z)) / det_l


def _run_sklearn_meanshift(pts: np.ndarray, bandwidth: float, *, bin_seeding: bool) -> int:
    from sklearn.cluster import MeanShift

    ms = MeanShift(bandwidth=bandwidth, bin_seeding=bin_seeding, n_jobs=1).fit(pts)
    return int(len(ms.cluster_centers_))


def bench_kde() -> list[dict[str, Any]]:
    kde_rows: list[dict[str, Any]] = []
    for n in (1000, 2000, 4000, 8000, 16000):
        rng = np.random.default_rng(11)
        modes = np.array([[-3.0, -2.0], [3.0, -1.5], [2.5, 3.0], [-2.5, 2.5]])
        pts = np.ascontiguousarray(
            modes[rng.integers(0, 4, size=n)] + rng.normal(0.0, 0.85, size=(n, 2)),
            dtype=np.float64,
        )
        kde_obj = gaussian_kde(pts.T, bw_method="scott")
        chol = np.linalg.cholesky(kde_obj.covariance)
        det_l = float(np.prod(np.diag(chol)))
        norm_const = 1.0 / (n * 2.0 * math.pi * det_l)

        exact = kde_obj(pts.T)
        err0 = _rel_l2(_eval_kde_fmm(pts, chol, norm_const, 0), exact)
        err1 = _rel_l2(_eval_kde_fmm(pts, chol, norm_const, 1), exact)
        err_bh2 = _rel_l2(_eval_kde_bh2(pts, chol, norm_const), exact)
        err_sk = _rel_l2(_eval_kde_sklearn(pts, chol, det_l), exact)

        reps = 5 if n <= 4000 else 3
        t_fmm0 = _median_ms(_eval_kde_fmm, pts, chol, norm_const, 0, reps=reps, warmup=1)
        t_fmm1 = _median_ms(_eval_kde_fmm, pts, chol, norm_const, 1, reps=reps, warmup=1)
        t_bh2 = _median_ms(_eval_kde_bh2, pts, chol, norm_const, reps=reps, warmup=1)
        t_sk = _median_ms(_eval_kde_sklearn, pts, chol, det_l, reps=reps, warmup=1)
        t_scipy = _median_ms(_eval_kde_scipy, pts, reps=reps, warmup=1)
        kde_rows.append(
            {
                "n": n,
                "fmm0_ms": t_fmm0,
                "fmm0_err": err0,
                "fmm1_ms": t_fmm1,
                "fmm1_err": err1,
                "bh2_ms": t_bh2,
                "bh2_err": err_bh2,
                "sklearn_kde_ms": t_sk,
                "sklearn_kde_err": err_sk,
                "scipy_kde_ms": t_scipy,
            }
        )
        print(
            f"  [kde] n={n:5d}: fmm0={t_fmm0:6.2f} (e={err0:.1e}) | "
            f"fmm1={t_fmm1:6.2f} (e={err1:.1e}) | bh2={t_bh2:6.2f} | "
            f"sklearn={t_sk:6.2f} | scipy={t_scipy:7.2f} ms"
        )
    return kde_rows


def bench_mean_shift() -> list[dict[str, Any]]:
    ms_rows: list[dict[str, Any]] = []
    bw_flat = 2.0
    bw_gauss = 0.5 * bw_flat  # Match 2D second moment: Var(flat ball R) = R^2 / 4 = sigma^2.
    for n in (250, 500, 1000, 2000, 4000):
        rng = np.random.default_rng(11)
        modes = np.array([[-3.0, -2.0], [3.0, -1.5], [2.5, 3.0], [-2.5, 2.5]])
        pts = np.ascontiguousarray(
            modes[rng.integers(0, 4, size=n)] + rng.normal(0.0, 0.75, size=(n, 2)),
            dtype=np.float64,
        )
        r_fmm = mean_shift(pts, bandwidth=bw_gauss, kernel="gaussian")
        r_blur_g = mean_shift(pts, bandwidth=bw_gauss, kernel="gaussian", blur=True)
        r_flat = mean_shift(pts, bandwidth=bw_flat, kernel="flat")
        r_blur_f = mean_shift(pts, bandwidth=bw_flat, kernel="flat", blur=True)
        r_bin_g = mean_shift(pts, bandwidth=bw_gauss, kernel="gaussian", bin_seeding=True)
        r_bin_f = mean_shift(pts, bandwidth=bw_flat, kernel="flat", bin_seeding=True)
        k_sk_all = _run_sklearn_meanshift(pts, bw_flat, bin_seeding=False)
        k_sk_bin = _run_sklearn_meanshift(pts, bw_flat, bin_seeding=True)
        counts = (
            r_fmm.n_modes,
            r_blur_g.n_modes,
            r_flat.n_modes,
            r_blur_f.n_modes,
            r_bin_g.n_modes,
            r_bin_f.n_modes,
            k_sk_all,
            k_sk_bin,
        )
        assert all(c == 4 for c in counts), f"n={n}: modes={counts}"

        reps = 3 if n <= 1000 else 2
        t_fmm = _median_ms(
            mean_shift, pts, bandwidth=bw_gauss, kernel="gaussian", reps=reps, warmup=1
        )
        t_blur_g = _median_ms(
            mean_shift, pts, bandwidth=bw_gauss, kernel="gaussian", blur=True, reps=reps, warmup=1
        )
        t_flat = _median_ms(mean_shift, pts, bandwidth=bw_flat, kernel="flat", reps=reps, warmup=1)
        t_blur_f = _median_ms(
            mean_shift, pts, bandwidth=bw_flat, kernel="flat", blur=True, reps=reps, warmup=1
        )
        t_bin_g = _median_ms(
            mean_shift,
            pts,
            bandwidth=bw_gauss,
            kernel="gaussian",
            bin_seeding=True,
            reps=reps,
            warmup=1,
        )
        t_bin_f = _median_ms(
            mean_shift,
            pts,
            bandwidth=bw_flat,
            kernel="flat",
            bin_seeding=True,
            reps=reps,
            warmup=1,
        )
        t_sk_all = _median_ms(
            _run_sklearn_meanshift,
            pts,
            bw_flat,
            bin_seeding=False,
            reps=3 if n <= 1000 else 1,
            warmup=1 if n <= 2000 else 0,
        )
        t_sk_bin = _median_ms(
            _run_sklearn_meanshift,
            pts,
            bw_flat,
            bin_seeding=True,
            reps=reps,
            warmup=1,
        )
        ms_rows.append(
            {
                "n": n,
                "bandwidth": bw_flat,
                "fmm_ms": t_fmm,
                "blur_gauss_ms": t_blur_g,
                "flat_kd_ms": t_flat,
                "blur_flat_ms": t_blur_f,
                "bin_gauss_ms": t_bin_g,
                "bin_flat_ms": t_bin_f,
                "sklearn_all_ms": t_sk_all,
                "sklearn_bin_ms": t_sk_bin,
                "n_iter_fmm": r_fmm.n_iter,
                "n_iter_blur_gauss": r_blur_g.n_iter,
                "n_iter_flat": r_flat.n_iter,
                "n_iter_blur_flat": r_blur_f.n_iter,
                "n_seeds_gauss": int(len(r_bin_g.shifted)),
                "n_seeds_flat": int(len(r_bin_f.shifted)),
                "modes": 4,
            }
        )
        print(
            f"  [mean_shift] n={n:4d}: fmm={t_fmm:6.2f} | blur_g={t_blur_g:6.2f} | "
            f"flat={t_flat:5.2f} | blur_f={t_blur_f:5.2f} | sk(all)={t_sk_all:7.2f} || "
            f"bin_g={t_bin_g:5.2f} | bin_f={t_bin_f:4.2f} | sk(bin)={t_sk_bin:5.2f} ms"
        )
    return ms_rows


# ---------------------------------------------------------------------------
# 4. Geometric Network Spanners vs. Naive O(n^2 log n) Greedy Spanner
# ---------------------------------------------------------------------------


def _naive_greedy_spanner(pts: np.ndarray, t: float) -> tuple[int, float]:
    """Reference greedy t-spanner: sort all pairs and insert if current shortest path > t * d."""
    n = len(pts)
    dmat = squareform(pdist(pts, metric="euclidean"))
    iu, iv = np.triu_indices(n, k=1)
    dists = dmat[iu, iv]
    order = np.argsort(dists)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    n_edges = 0
    for idx in order:
        u, v, w = int(iu[idx]), int(iv[idx]), float(dists[idx])
        limit = t * w
        # Bounded Dijkstra from u to v up to distance `limit`.
        dist_u = [math.inf] * n
        dist_u[u] = 0.0
        pq: list[tuple[float, int]] = [(0.0, u)]
        reached = False
        while pq:
            d_cur, node = heapq.heappop(pq)
            if d_cur > limit:
                break
            if node == v:
                reached = True
                break
            if d_cur > dist_u[node]:
                continue
            for nb, ew in adj[node]:
                nd = d_cur + ew
                if nd <= limit and nd < dist_u[nb]:
                    dist_u[nb] = nd
                    heapq.heappush(pq, (nd, nb))
        if not reached:
            adj[u].append((v, w))
            adj[v].append((u, w))
            n_edges += 1
    return n_edges, t


def _verify_spanner_stretch(pts: np.ndarray, edges: np.ndarray, weights: np.ndarray) -> float:
    n = len(pts)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.concatenate([weights, weights])
    g = csr_array((data, (rows, cols)), shape=(n, n))
    sp_dist = shortest_path(g, directed=False)
    euc = squareform(pdist(pts, metric="euclidean"))
    mask = euc > 1e-12
    return float(np.max(sp_dist[mask] / euc[mask]))


def _run_spanner(pts: np.ndarray, t_val: float, method: str) -> object:
    return t_spanner(SplitTree(pts), t=t_val, method=method)  # pyrefly: ignore[bad-argument-type]


def _run_delaunay_edges(pts: np.ndarray) -> int:
    tri = Delaunay(pts)
    sim = tri.simplices
    e0 = np.sort(sim[:, [0, 1]], axis=1)
    e1 = np.sort(sim[:, [1, 2]], axis=1)
    e2 = np.sort(sim[:, [0, 2]], axis=1)
    all_e = np.vstack((e0, e1, e2))
    return int(np.unique(all_e, axis=0).shape[0])


def bench_spanners() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    t_val = 2.0
    for n in (150, 300, 600, 1200, 2400):
        rng = np.random.default_rng(23)
        centers = rng.uniform(0.0, 20.0, size=(6, 2))
        pts = np.ascontiguousarray(
            centers[rng.integers(0, 6, size=n)] + rng.normal(0.0, 1.2, size=(n, 2)),
            dtype=np.float64,
        )
        st = SplitTree(pts)
        sp_g = t_spanner(st, t=t_val, method="greedy")
        sp_p = t_spanner(st, t=t_val, method="pruned")
        sp_w = t_spanner(st, t=t_val, method="wspd")
        del_edges = _run_delaunay_edges(pts)
        emp_stretch = _verify_spanner_stretch(pts, sp_g.edges, sp_g.weights) if n <= 600 else None
        if emp_stretch is not None:
            assert emp_stretch <= t_val + 1e-9

        reps = 5 if n <= 1200 else 3
        t_st_g = _median_ms(_run_spanner, pts, t_val, "greedy", reps=reps, warmup=1)
        t_pruned = _median_ms(_run_spanner, pts, t_val, "pruned", reps=reps, warmup=1)
        t_wspd = _median_ms(_run_spanner, pts, t_val, "wspd", reps=reps, warmup=1)
        t_del = _median_ms(_run_delaunay_edges, pts, reps=reps, warmup=1)
        t_greedy: float | None = None
        greedy_edges: int | None = None
        if n <= 600:
            greedy_edges, _ = _naive_greedy_spanner(pts, t_val)
            assert greedy_edges == len(sp_g.edges)
            t_greedy = _median_ms(
                _naive_greedy_spanner, pts, t_val, reps=3 if n <= 300 else 1, warmup=1
            )
        rows.append(
            {
                "n": n,
                "t": t_val,
                "st_greedy_ms": t_st_g,
                "st_greedy_edges": int(len(sp_g.edges)),
                "pruned_ms": t_pruned,
                "pruned_edges": int(len(sp_p.edges)),
                "wspd_ms": t_wspd,
                "wspd_edges": int(len(sp_w.edges)),
                "delaunay_ms": t_del,
                "delaunay_edges": del_edges,
                "emp_stretch": round(emp_stretch, 3) if emp_stretch is not None else None,
                "greedy_ms": t_greedy,
                "greedy_edges": greedy_edges,
            }
        )
        gr_s = f"{t_greedy:7.2f}" if t_greedy is not None else "      —"
        print(
            f"  [spanner] n={n:4d}: greedy={t_st_g:6.2f} ms ({len(sp_g.edges):4d} e) | "
            f"pruned={t_pruned:6.2f} ms ({len(sp_p.edges):4d} e) | "
            f"wspd={t_wspd:6.2f} ms ({len(sp_w.edges):6d} e) | "
            f"delaunay={t_del:5.2f} ms ({del_edges:4d} e) | naive={gr_s} ms"
        )
    return rows


# ---------------------------------------------------------------------------
# 5. Dynamic Spatial Culling & Klee 2D Coverage Footprints
# ---------------------------------------------------------------------------


def _verify_sbt_cull(
    pts: np.ndarray,
    move_ids: np.ndarray,
    new_pos: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    domain: tuple[float, float, float, float],
    order: int,
) -> int:
    tree = SpatialBTree(pts, bounds=domain, order=order)
    tree.remove(move_ids)
    tree.insert(new_pos)
    _, hits = tree.query_box(lo, hi)
    return int(len(hits))


def _bench_sbt_dynamic(
    pts: np.ndarray,
    move_ids: np.ndarray,
    new_pos: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    domain: tuple[float, float, float, float],
    ref_hits: int,
    order: int,
    reps: int,
) -> float:
    samples: list[float] = []
    for rep in range(reps + 1):
        tree = SpatialBTree(pts, bounds=domain, order=order)
        t0 = time.perf_counter()
        tree.remove(move_ids)
        tree.insert(new_pos)
        _, hits = tree.query_box(lo, hi)
        dt = (time.perf_counter() - t0) * 1000.0
        assert len(hits) == ref_hits
        if rep > 0:
            samples.append(dt)
    return round(float(np.median(samples)), 3)


def _run_ckdtree_rebuild(
    pts: np.ndarray,
    move_ids: np.ndarray,
    new_pos: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> int:
    arr = pts.copy()
    arr[move_ids] = new_pos
    kd = cKDTree(arr)
    hits = 0
    for b in range(len(lo)):
        ctr = 0.5 * (lo[b] + hi[b])
        rad = float(np.max(0.5 * (hi[b] - lo[b])))
        cand = kd.query_ball_point(ctr, rad, p=math.inf)
        if cand:
            sub = arr[cand]
            m = (
                (sub[:, 0] >= lo[b, 0])
                & (sub[:, 0] <= hi[b, 0])
                & (sub[:, 1] >= lo[b, 1])
                & (sub[:, 1] <= hi[b, 1])
            )
            hits += int(np.count_nonzero(m))
    return hits


def _run_numpy_cull(
    pts: np.ndarray,
    move_ids: np.ndarray,
    new_pos: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> int:
    arr = pts.copy()
    arr[move_ids] = new_pos
    hits = 0
    for b in range(len(lo)):
        m = (
            (arr[:, 0] >= lo[b, 0])
            & (arr[:, 0] <= hi[b, 0])
            & (arr[:, 1] >= lo[b, 1])
            & (arr[:, 1] <= hi[b, 1])
        )
        hits += int(np.count_nonzero(m))
    return hits


def bench_spatial_coverage() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cull_rows: list[dict[str, Any]] = []
    n_moves = 200
    n_boxes = 200
    domain = (0.0, 0.0, 100.0, 100.0)
    for n in (2000, 5000, 10000, 25000, 50000):
        rng = np.random.default_rng(31)
        pts = np.ascontiguousarray(rng.uniform(0.0, 100.0, size=(n, 2)), dtype=np.float64)
        move_ids = rng.choice(n, size=n_moves, replace=False).astype(np.int64)
        new_pos = np.ascontiguousarray(rng.uniform(0.0, 100.0, size=(n_moves, 2)), dtype=np.float64)
        lo = np.ascontiguousarray(rng.uniform(0.0, 85.0, size=(n_boxes, 2)), dtype=np.float64)
        hi = np.ascontiguousarray(lo + rng.uniform(5.0, 15.0, size=(n_boxes, 2)), dtype=np.float64)

        ref_hits = _run_numpy_cull(pts, move_ids, new_pos, lo, hi)
        assert _verify_sbt_cull(pts, move_ids, new_pos, lo, hi, domain, 16) == ref_hits
        assert _verify_sbt_cull(pts, move_ids, new_pos, lo, hi, domain, 32) == ref_hits
        assert _run_ckdtree_rebuild(pts, move_ids, new_pos, lo, hi) == ref_hits

        reps = 5 if n <= 25000 else 3
        t_sbt16 = _bench_sbt_dynamic(pts, move_ids, new_pos, lo, hi, domain, ref_hits, 16, reps)
        t_sbt32 = _bench_sbt_dynamic(pts, move_ids, new_pos, lo, hi, domain, ref_hits, 32, reps)
        t_ckd = _median_ms(
            _run_ckdtree_rebuild, pts, move_ids, new_pos, lo, hi, reps=reps, warmup=1
        )
        t_np = _median_ms(_run_numpy_cull, pts, move_ids, new_pos, lo, hi, reps=reps, warmup=1)
        cull_rows.append(
            {
                "n": n,
                "sbt16_ms": t_sbt16,
                "sbt32_ms": t_sbt32,
                "ckdtree_rebuild_ms": t_ckd,
                "numpy_mask_ms": t_np,
            }
        )
        print(
            f"  [cull] n={n:5d}: sbt(B=16)={t_sbt16:5.2f} | sbt(B=32)={t_sbt32:5.2f} | "
            f"ckdtree_rebuild={t_ckd:6.2f} | numpy={t_np:6.2f} ms"
        )

    klee_rows: list[dict[str, Any]] = []
    for n in (1000, 5000, 10000, 25000, 50000):
        rng = np.random.default_rng(37)
        x0 = rng.uniform(0.0, 95.0, size=n)
        y0 = rng.uniform(0.0, 95.0, size=n)
        rects = np.ascontiguousarray(
            np.column_stack(
                [x0, y0, x0 + rng.uniform(0.5, 4.0, size=n), y0 + rng.uniform(0.5, 4.0, size=n)]
            ),
            dtype=np.float64,
        )
        t_area = _median_ms(union_area_2d, rects, reps=5, warmup=1)
        t_perim = _median_ms(union_perimeter_2d, rects, reps=5, warmup=1)
        klee_rows.append({"n": n, "area_ms": t_area, "perimeter_ms": t_perim})
        print(f"  [klee] n={n:5d}: area={t_area:6.2f} | perimeter={t_perim:6.2f} ms")
    return cull_rows, klee_rows


# ---------------------------------------------------------------------------
# 6. Metric Coresets & Farthest-Point Sampling vs. Naive NumPy Gonzalez
# ---------------------------------------------------------------------------


def _numpy_gonzalez_fps(pts: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.empty(k, dtype=np.int64)
    radii = np.empty(k, dtype=np.float64)
    order[0] = 0
    radii[0] = math.inf
    min_d2 = np.sum((pts - pts[0]) ** 2, axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(min_d2))
        order[i] = nxt
        radii[i] = math.sqrt(float(min_d2[nxt]))
        d2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
        np.minimum(min_d2, d2, out=min_d2)
    return order, radii


def bench_coresets() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    k = 64
    for n in (2000, 4000, 8000, 16000, 32000):
        rng = np.random.default_rng(43)
        n_main = int(0.9 * n)
        n_rare = (n - n_main) // 2
        pts = np.ascontiguousarray(
            np.vstack(
                [
                    rng.normal([0.0, 0.0], 1.5, size=(n_main, 2)),
                    rng.normal([7.0, 5.0], 0.4, size=(n_rare, 2)),
                    rng.normal([-6.5, 4.5], 0.4, size=(n - n_main - n_rare, 2)),
                ]
            ),
            dtype=np.float64,
        )
        p_exact = greedy_permutation(pts, max_points=k, approx=1.0)
        _, ref_radii = _numpy_gonzalez_fps(pts, k)
        assert abs(float(p_exact.radii[-1]) - float(ref_radii[-1])) < 1e-10

        reps = 5 if n <= 16000 else 3
        t_exact = _median_ms(greedy_permutation, pts, max_points=k, approx=1.0, reps=reps, warmup=1)
        t_approx = _median_ms(
            greedy_permutation, pts, max_points=k, approx=1.1, reps=reps, warmup=1
        )
        t_np = _median_ms(_numpy_gonzalez_fps, pts, k, reps=reps, warmup=1)
        rows.append(
            {
                "n": n,
                "k": k,
                "exact_ms": t_exact,
                "approx_ms": t_approx,
                "numpy_fps_ms": t_np,
            }
        )
        print(
            f"  [coreset] n={n:5d} (k={k}): exact={t_exact:5.2f} | approx={t_approx:5.2f} | "
            f"numpy_fps={t_np:6.2f} ms"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark application guides.")
    parser.add_argument(
        "--only",
        choices=("all", "fdl", "hdbscan", "kde", "mean_shift", "spanners", "coverage", "coresets"),
        default="all",
    )
    args = parser.parse_args()

    payload: dict[str, Any] = (
        json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {}
    )
    payload["metadata"] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "threads": 1,
    }

    if args.only in ("all", "fdl"):
        print("Running Force-Directed Graph Layout benchmark...")
        payload["force_directed"] = bench_force_directed()
    if args.only in ("all", "hdbscan"):
        print("Running HDBSCAN / Robust Single Linkage benchmark...")
        payload["hdbscan"] = bench_hdbscan()
    if args.only in ("all", "kde"):
        print("Running 2D KDE benchmark...")
        payload["kde"] = bench_kde()
    if args.only in ("all", "mean_shift"):
        print("Running Mean-Shift benchmark...")
        payload["mean_shift"] = bench_mean_shift()
    if args.only in ("all", "spanners"):
        print("Running Geometric Network Spanners benchmark...")
        payload["spanners"] = bench_spanners()
    if args.only in ("all", "coverage"):
        print("Running Dynamic Spatial Culling & Coverage benchmarks...")
        cull_rows, klee_rows = bench_spatial_coverage()
        payload["spatial_culling"] = cull_rows
        payload["klee_coverage"] = klee_rows
    if args.only in ("all", "coresets"):
        print("Running Metric Coresets & FPS benchmark...")
        payload["coresets"] = bench_coresets()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
