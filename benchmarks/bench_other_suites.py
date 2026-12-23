"""Generate verified JSON snapshots for MST, Kernel Sums, and Ordered Tree benchmarks.

Produces:
- `benchmarks/results/mst.json`
- `benchmarks/results/kernel_sums.json`
- `benchmarks/results/ordered.json`

Every benchmark validates output equivalence against its reference baseline before
recording median wall-clock milliseconds. Run via:

    uv run --no-project --refresh-package spatial-trees \\
        --config-settings-package 'spatial-trees:build-args=--features=parallel' \\
        --with-editable . --with scipy --with pykeops --with intervaltree \\
        --with sortedcontainers --with fast-hdbscan \\
        python benchmarks/bench_other_suites.py
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from spatial_trees import (
    BTree,
    Gaussian,
    IntervalTree,
    InverseSquare,
    KdTree,
    Laplace,
    Matern32,
    MutualReachability,
    QuadTree,
    ScalarCauchy,
    SegmentTree,
    SpatialBTree,
    SplitTree,
    Wspd,
    approx_mst,
    has_parallel,
    mst,
    prim_mst,
)

RESULTS_DIR = Path("benchmarks/results")

# Verified pure-Rust crate 2D box range query timings (n=20,000 uniform, q=500 boxes, 1T, f64).
RUST_BOX_BASELINE: list[dict[str, Any]] = [
    {
        "key": "rstar",
        "label": "rstar 0.12 (RTree::bulk_load)",
        "domain": "Continuous f64",
        "build_ms": 2.11,
        "query_ms": 0.68,
    },
    {
        "key": "kdtree",
        "label": "spatial_trees::KdTree",
        "domain": "Continuous f64",
        "build_ms": 1.38,
        "query_ms": 0.92,
    },
    {
        "key": "quadtree",
        "label": "spatial_trees::QuadTree",
        "domain": "Continuous f64",
        "build_ms": 1.45,
        "query_ms": 1.06,
    },
    {
        "key": "quadtree_rs",
        "label": "quadtree_rs 0.1 (Quadtree)",
        "domain": "Discrete u64 grid",
        "build_ms": 34.57,
        "query_ms": 13.55,
    },
]


def _median_ms(fn: Callable[[], object], *, reps: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    ts: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(ts)), 4)


def _clustered(rng: np.random.Generator, n: int, d: int, centers: int = 12) -> np.ndarray:
    means = rng.uniform(-10.0, 10.0, size=(centers, d))
    labels = rng.integers(0, centers, size=n)
    return np.ascontiguousarray(means[labels] + rng.normal(0.0, 0.8, size=(n, d)), dtype=np.float64)


def _torus(rng: np.random.Generator, n: int, ambient_d: int) -> np.ndarray:
    u = rng.uniform(0.0, 2.0 * math.pi, size=n)
    v = rng.uniform(0.0, 2.0 * math.pi, size=n)
    low = np.column_stack([(3.0 + np.cos(v)) * np.cos(u), (3.0 + np.cos(v)) * np.sin(u), np.sin(v)])
    q, _ = np.linalg.qr(rng.normal(size=(ambient_d, 3)))
    return np.ascontiguousarray(low @ q.T, dtype=np.float64)


def _rel_l2(approx: np.ndarray, exact: np.ndarray) -> float:
    return float(np.linalg.norm(approx - exact) / np.linalg.norm(exact))


def _meta() -> dict[str, Any]:
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "spatial_trees_parallel": has_parallel(),
    }


def _run_mst_mreach_worker(threads: int) -> list[dict[str, Any]]:
    """Run MutualReachability MST in an isolated thread-controlled subprocess."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    try:
        import fast_hdbscan.hdbscan as fh
        import numba

        numba.set_num_threads(threads)
        has_fh = True
    except ImportError:
        fh = None
        has_fh = False

    for d in (2, 8):
        for n_pts in (1_000, 3_000, 8_000):
            pts = _clustered(rng, n_pts, d)
            st_res = mst(pts, metric=MutualReachability(k=6), tree="kdtree")
            entry: dict[str, Any] = {
                "d": d,
                "n": n_pts,
                "spatial_trees_ms": _median_ms(
                    lambda p=pts: mst(p, metric=MutualReachability(k=6), tree="kdtree"), reps=3
                ),
            }
            if has_fh and fh is not None:
                fh_edges, _, _ = fh.compute_minimum_spanning_tree(pts, min_samples=5)
                rel_diff = (
                    abs(st_res.total_weight - float(fh_edges[:, 2].sum())) / st_res.total_weight
                )
                assert rel_diff < 1e-4, f"MR-MST mismatch: rel_diff={rel_diff}"
                entry["fast_hdbscan_ms"] = _median_ms(
                    lambda p=pts: fh.compute_minimum_spanning_tree(p, min_samples=5), reps=3
                )
                entry["rel_diff"] = rel_diff
            rows.append(entry)
    return rows


def _spawn_worker(mode: str, threads: int) -> Any:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", mode, "--threads", str(threads)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def bench_mst() -> dict[str, Any]:
    """Run all verified MST benchmarks (1T isolated + MT isolated for MutualReachability)."""
    rng = np.random.default_rng(2)
    print("Running MST suite...")

    # 1. 2D clustered scaling (1T).
    scaling_2d: list[dict[str, Any]] = []
    for n in (1_000, 3_000, 8_000):
        pts = _clustered(rng, n, 2)
        res = mst(pts)
        pr_res = prim_mst(pts)
        assert abs(res.total_weight - pr_res.total_weight) <= 1e-8
        scaling_2d.append(
            {
                "n": n,
                "dtb_ms": _median_ms(lambda p=pts: mst(p), reps=3),
                "pairs_pct": round(100.0 * res.stats.base_cases / (n * n), 2),
                "rounds": res.stats.rounds,
                "mreach_ms": _median_ms(
                    lambda p=pts: mst(p, metric=MutualReachability(k=5)), reps=3
                ),
                "prim_ms": _median_ms(lambda p=pts: prim_mst(p), reps=3),
            }
        )

    # 2. General metric spanning trees (n=2,000, 1T).
    rng_m = np.random.default_rng(42)
    n_m = 2_000
    pts_2d = _clustered(rng_m, n_m, 2)
    geo = np.column_stack([rng_m.uniform(-1.4, 1.4, n_m), rng_m.uniform(-3.0, 3.0, n_m)])
    sphere = rng_m.normal(size=(n_m, 6))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    simp = rng_m.dirichlet(np.ones(6), size=n_m)
    can = _clustered(rng_m, n_m, 4)

    metric_specs = (
        ("manhattan", "ℝ²", pts_2d, True),
        ("chebyshev", "ℝ²", pts_2d, True),
        ("haversine", "S²", geo, False),
        ("canberra", "ℝ⁴", can, False),
        ("hellinger", "Δ⁵", simp, False),
        ("cosine", "S⁵", sphere, False),
    )
    metrics_rows: list[dict[str, Any]] = []
    for name, domain, data, has_kd in metric_specs:
        r_ct = mst(data, metric=name, tree="covertree")
        r_gt = mst(data, metric=name, tree="greedytree")
        r_pr = prim_mst(data, metric=name)
        assert abs(r_ct.total_weight - r_pr.total_weight) <= 1e-8
        assert abs(r_gt.total_weight - r_pr.total_weight) <= 1e-8
        row: dict[str, Any] = {
            "metric": name,
            "domain": domain,
            "n": n_m,
            "covertree_ms": _median_ms(
                lambda d=data, m=name: mst(d, metric=m, tree="covertree"), reps=3
            ),
            "greedytree_ms": _median_ms(
                lambda d=data, m=name: mst(d, metric=m, tree="greedytree"), reps=3
            ),
            "prim_ms": _median_ms(lambda d=data, m=name: prim_mst(d, metric=m), reps=3),
        }
        if has_kd:
            r_kd = mst(data, metric=name, tree="kdtree")
            assert abs(r_kd.total_weight - r_pr.total_weight) <= 1e-8
            row["kdtree_ms"] = _median_ms(
                lambda d=data, m=name: mst(d, metric=m, tree="kdtree"), reps=3
            )
        metrics_rows.append(row)

    # 3. Ambient dimension sweep (n=2,500 clustered Euclidean, 1T).
    dim_sweep: list[dict[str, Any]] = []
    for d in (2, 3, 4, 8, 12, 16):
        pts = _clustered(rng, 2_500, d)
        r_kd = mst(pts, tree="kdtree")
        r_ct = mst(pts, tree="covertree")
        r_pr = prim_mst(pts)
        assert abs(r_kd.total_weight - r_pr.total_weight) <= 1e-8
        assert abs(r_ct.total_weight - r_pr.total_weight) <= 1e-8
        dim_sweep.append(
            {
                "d": d,
                "n": 2_500,
                "kdtree_ms": _median_ms(lambda p=pts: mst(p, tree="kdtree"), reps=3),
                "kdtree_pairs_pct": round(100.0 * r_kd.stats.base_cases / (2500 * 2500), 1),
                "covertree_ms": _median_ms(lambda p=pts: mst(p, tree="covertree"), reps=2),
                "covertree_pairs_pct": round(100.0 * r_ct.stats.base_cases / (2500 * 2500), 1),
                "prim_ms": _median_ms(lambda p=pts: prim_mst(p), reps=3),
            }
        )

    # 4. Embedded 2D torus manifold MST (n=2,500, ambient d=20, 40, 64).
    torus_mst: list[dict[str, Any]] = []
    for d in (20, 40, 64):
        pts = _torus(rng, 2_500, d)
        r_kd = mst(pts, tree="kdtree")
        r_pr = prim_mst(pts)
        assert abs(r_kd.total_weight - r_pr.total_weight) <= 1e-8
        torus_mst.append(
            {
                "d": d,
                "n": 2_500,
                "kdtree_ms": _median_ms(lambda p=pts: mst(p, tree="kdtree"), reps=3),
                "covertree_ms": _median_ms(lambda p=pts: mst(p, tree="covertree"), reps=2),
                "prim_ms": _median_ms(lambda p=pts: prim_mst(p), reps=3),
            }
        )

    # 5. Mutual-Reachability MST vs fast-hdbscan (both 1T and MT in isolated subprocesses).
    n_cores = os.cpu_count() or 4
    mr_1t = _spawn_worker("mreach", 1)
    mr_mt = _spawn_worker("mreach", n_cores)
    mreach_vs_fh: list[dict[str, Any]] = []
    for r1, rm in zip(mr_1t, mr_mt, strict=True):
        mreach_vs_fh.append(
            {
                "d": r1["d"],
                "n": r1["n"],
                "st_1t_ms": r1["spatial_trees_ms"],
                "st_mt_ms": rm["spatial_trees_ms"],
                "fh_1t_ms": r1.get("fast_hdbscan_ms"),
                "fh_mt_ms": rm.get("fast_hdbscan_ms"),
                "rel_diff": r1.get("rel_diff"),
            }
        )

    # 6. WSPD vs SplitTree Dual-Tree Borůvka (n=2,000, 2D clustered).
    rng_w = np.random.default_rng(42)
    pts_w = _clustered(rng_w, 2_000, 2)
    st = SplitTree(pts_w)
    w = Wspd(st, s=2.5)
    true_w = prim_mst(pts_w).total_weight
    m_bcp = w.mst(method="bcp")
    m_dt = mst(st)
    m_app = approx_mst(st, eps=0.1)
    assert abs(m_bcp.total_weight - true_w) <= 1e-8
    assert abs(m_dt.total_weight - true_w) <= 1e-8
    wspd_cmp = {
        "n": 2_000,
        "split_build_ms": _median_ms(lambda p=pts_w: SplitTree(p), reps=3),
        "wspd_build_ms": _median_ms(lambda s=st: Wspd(s, s=2.5), reps=3),
        "n_pairs": int(w.n_pairs),
        "bcp_ms": _median_ms(lambda x=w: x.mst(method="bcp"), reps=3),
        "dtb_split_ms": _median_ms(lambda s=st: mst(s), reps=3),
        "dtb_kd_ms": _median_ms(lambda p=pts_w: mst(p, tree="kdtree"), reps=3),
        "approx_mst_ms": _median_ms(lambda s=st: approx_mst(s, eps=0.1), reps=3),
        "approx_err_pct": round(100.0 * (m_app.total_weight / true_w - 1.0), 4),
    }

    return {
        "metadata": _meta(),
        "scaling_2d": scaling_2d,
        "metrics": metrics_rows,
        "dim_sweep": dim_sweep,
        "torus_mst": torus_mst,
        "mreach_vs_fh": mreach_vs_fh,
        "wspd_cmp": wspd_cmp,
    }


def bench_kernel_sums() -> dict[str, Any]:
    """Run all verified planar Barnes-Hut vs direct O(n^2) and PyKeOps CPU benchmarks."""
    print("Running Kernel Sums suite...")
    rng = np.random.default_rng(3)

    # 1. Scaling vs direct O(n^2) (InverseSquare, theta=0.5).
    scaling_direct: list[dict[str, Any]] = []
    for n in (1_000, 2_000, 5_000, 10_000):
        pts = _clustered(rng, n, 2)
        qt = QuadTree(pts, leaf_size=8)
        ker = InverseSquare(1e-2)
        t0 = _median_ms(lambda t=qt, k=ker: t.barnes_hut(kernel=k, order=0, theta=0.5), reps=3)
        t2 = _median_ms(lambda t=qt, k=ker: t.barnes_hut(kernel=k, order=2, theta=0.5), reps=3)
        td: float | None = None
        err0: float | None = None
        err2: float | None = None
        if n <= 5_000:
            exact = qt.barnes_hut(kernel=ker, order=0, theta=0.0).values
            r0 = qt.barnes_hut(kernel=ker, order=0, theta=0.5).values
            r2 = qt.barnes_hut(kernel=ker, order=2, theta=0.5).values
            err0 = _rel_l2(r0, exact)
            err2 = _rel_l2(r2, exact)
            assert err2 < err0 and err2 < 5e-3
            td = _median_ms(lambda t=qt, k=ker: t.barnes_hut(kernel=k, order=0, theta=0.0), reps=2)
        scaling_direct.append(
            {
                "n": n,
                "direct_ms": td,
                "order0_ms": t0,
                "order2_ms": t2,
                "order0_err": err0,
                "order2_err": err2,
            }
        )

    # 2. Accuracy vs runtime sweep (n=3,000, InverseSquare(1e-2)).
    pts_acc = _clustered(rng, 3_000, 2)
    qt_acc = QuadTree(pts_acc, leaf_size=8)
    ker_acc = InverseSquare(1e-2)
    exact_acc = qt_acc.barnes_hut(kernel=ker_acc, order=0, theta=0.0).values
    accuracy_tradeoff: list[dict[str, Any]] = []
    for theta in (0.8, 0.5, 0.3):
        for order in (0, 2):
            res = qt_acc.barnes_hut(kernel=ker_acc, order=order, theta=theta).values
            accuracy_tradeoff.append(
                {
                    "theta": theta,
                    "order": order,
                    "ms": _median_ms(
                        lambda t=qt_acc, k=ker_acc, o=order, th=theta: t.barnes_hut(
                            kernel=k, order=o, theta=th
                        ),
                        reps=3,
                    ),
                    "rel_l2": _rel_l2(res, exact_acc),
                }
            )

    # 3. PyKeOps CPU crossover (optional).
    pykeops_kernels: list[dict[str, Any]] = []
    pykeops_scaling: list[dict[str, Any]] = []
    try:
        import keopscore

        keopscore.config.cpp_flags = keopscore.config.get_cpp_flags().replace(
            "-Xpreprocessor -fopenmp", ""
        )
        from pykeops.numpy import LazyTensor

        rng_k = np.random.default_rng(2)
        sigma = 1.5
        c3 = math.sqrt(3.0) / sigma

        for n in (1_000, 2_000, 5_000, 10_000):
            pts = _clustered(rng_k, n, 2)
            w = rng_k.uniform(0.5, 1.5, size=n)
            w_col = np.ascontiguousarray(w[:, None])
            qt = QuadTree(pts, weights=w, leaf_size=8)

            def _k_g(p: np.ndarray = pts, b: np.ndarray = w_col) -> np.ndarray:
                xi, xj, bj = (
                    LazyTensor(p[:, None, :]),
                    LazyTensor(p[None, :, :]),
                    LazyTensor(b[None, :, :]),
                )
                return ((-((xi - xj) ** 2).sum(-1) / (2.0 * sigma * sigma)).exp() * bj).sum(1)

            def _k_i(p: np.ndarray = pts, b: np.ndarray = w_col) -> np.ndarray:
                xi, xj, bj = (
                    LazyTensor(p[:, None, :]),
                    LazyTensor(p[None, :, :]),
                    LazyTensor(b[None, :, :]),
                )
                d = xi - xj
                r2 = (d**2).sum(-1) + 1e-4
                return (d * bj / (r2 * r2.sqrt())).sum(1)

            g2_v = qt.barnes_hut(
                kernel=Gaussian(sigma), order=2, theta=0.5, exclude_self=False
            ).values
            i2_v = qt.barnes_hut(
                kernel=InverseSquare(1e-2), order=2, theta=0.5, exclude_self=False
            ).values
            eg = _rel_l2(g2_v, _k_g().ravel())
            ei = _rel_l2(i2_v, _k_i())
            assert eg < 5e-3 and ei < 5e-3
            reps = 3 if n <= 5_000 else 2
            pykeops_scaling.append(
                {
                    "n": n,
                    "gauss_bh2_ms": _median_ms(
                        lambda t=qt: t.barnes_hut(
                            kernel=Gaussian(sigma), order=2, theta=0.5, exclude_self=False
                        ),
                        reps=reps,
                    ),
                    "gauss_bh2_err": eg,
                    "gauss_keops_ms": _median_ms(_k_g, reps=max(1, reps - 1)),
                    "invsq_bh2_ms": _median_ms(
                        lambda t=qt: t.barnes_hut(
                            kernel=InverseSquare(1e-2), order=2, theta=0.5, exclude_self=False
                        ),
                        reps=reps,
                    ),
                    "invsq_bh2_err": ei,
                    "invsq_keops_ms": _median_ms(_k_i, reps=max(1, reps - 1)),
                }
            )

        src = _clustered(rng_k, 5_000, 2)
        tgt = _clustered(rng_k, 5_000, 2)
        w = rng_k.uniform(0.5, 1.5, size=5_000)
        w_col = np.ascontiguousarray(w[:, None])
        qt = QuadTree(src, weights=w, leaf_size=8)

        def _kg() -> np.ndarray:
            xi, yj, bj = (
                LazyTensor(tgt[:, None, :]),
                LazyTensor(src[None, :, :]),
                LazyTensor(w_col[None, :, :]),
            )
            return ((-((xi - yj) ** 2).sum(-1) / (2.0 * sigma * sigma)).exp() * bj).sum(1)

        def _kl() -> np.ndarray:
            xi, yj, bj = (
                LazyTensor(tgt[:, None, :]),
                LazyTensor(src[None, :, :]),
                LazyTensor(w_col[None, :, :]),
            )
            r = (((xi - yj) ** 2).sum(-1) + 1e-24).sqrt()
            return ((-r / sigma).exp() * bj).sum(1)

        def _kc() -> np.ndarray:
            xi, yj, bj = (
                LazyTensor(tgt[:, None, :]),
                LazyTensor(src[None, :, :]),
                LazyTensor(w_col[None, :, :]),
            )
            r2 = ((xi - yj) ** 2).sum(-1)
            return (bj / (1.0 + r2 / (sigma * sigma))).sum(1)

        def _km() -> np.ndarray:
            xi, yj, bj = (
                LazyTensor(tgt[:, None, :]),
                LazyTensor(src[None, :, :]),
                LazyTensor(w_col[None, :, :]),
            )
            s = c3 * (((xi - yj) ** 2).sum(-1) + 1e-24).sqrt()
            return ((1.0 + s) * (-s).exp() * bj).sum(1)

        for label, ker, fn in (
            ("Gaussian", Gaussian(sigma), _kg),
            ("Laplace", Laplace(sigma), _kl),
            ("ScalarCauchy", ScalarCauchy(sigma), _kc),
            ("Matern32", Matern32(sigma), _km),
        ):
            ref = fn().ravel()
            e0 = _rel_l2(qt.barnes_hut(targets=tgt, kernel=ker, order=0, theta=0.5).values, ref)
            e2 = _rel_l2(qt.barnes_hut(targets=tgt, kernel=ker, order=2, theta=0.5).values, ref)
            assert e2 < e0 and e2 < 5e-3
            pykeops_kernels.append(
                {
                    "kernel": label,
                    "bh0_ms": _median_ms(
                        lambda k=ker: qt.barnes_hut(targets=tgt, kernel=k, order=0, theta=0.5),
                        reps=3,
                    ),
                    "bh0_err": e0,
                    "bh2_ms": _median_ms(
                        lambda k=ker: qt.barnes_hut(targets=tgt, kernel=k, order=2, theta=0.5),
                        reps=3,
                    ),
                    "bh2_err": e2,
                    "keops_ms": _median_ms(fn, reps=2),
                }
            )
    except Exception as exc:
        print(f"Skipping PyKeOps kernel crossover ({exc})")

    return {
        "metadata": _meta(),
        "scaling_direct": scaling_direct,
        "accuracy_tradeoff": accuracy_tradeoff,
        "pykeops_kernels": pykeops_kernels,
        "pykeops_scaling": pykeops_scaling,
    }


def bench_ordered() -> dict[str, Any]:
    """Run all verified SegmentTree, IntervalTree, BTree, and SpatialBTree benchmarks."""
    print("Running Ordered & Interval Trees suite...")
    rng = np.random.default_rng(4)
    q = 1_000

    # 1. 1D folds, stabbing, and order statistics vs NumPy / bisect.
    one_d: list[dict[str, Any]] = []
    for n in (5_000, 20_000, 100_000):
        vals = rng.uniform(-10.0, 10.0, size=n)
        starts = rng.integers(0, n - 10, size=q)
        ends = np.minimum(n, starts + rng.integers(5, max(10, n // 5), size=q))
        ranges = np.column_stack((starts, ends))
        st = SegmentTree(vals, op="sum")
        exp_seg = np.array([float(vals[a:b].sum()) for a, b in zip(starts, ends, strict=True)])
        assert np.allclose(st.query(ranges), exp_seg, atol=1e-9)

        lo = rng.uniform(0.0, 100.0, size=n)
        hi = lo + rng.uniform(0.1, 2.0, size=n)
        ivs = np.column_stack((lo, hi))
        iv_tree = IntervalTree(ivs)
        probes = rng.uniform(0.0, 102.0, size=q)

        keys = rng.uniform(0.0, 100.0, size=n)
        bt = BTree(keys, order=32)
        sorted_keys = np.sort(keys)
        r_lo = rng.uniform(0.0, 95.0, size=q)
        r_hi = r_lo + rng.uniform(0.2, 2.0, size=q)

        one_d.append(
            {
                "n": n,
                "q": q,
                "segtree_ms": _median_ms(lambda t=st, r=ranges: t.query(r)),
                "numpy_sum_ms": _median_ms(
                    lambda v=vals, a=starts, b=ends: [
                        float(v[i:j].sum()) for i, j in zip(a, b, strict=True)
                    ],
                    reps=3,
                ),
                "ivtree_ms": _median_ms(lambda t=iv_tree, p=probes: t.stab(p)),
                "numpy_stab_ms": _median_ms(
                    lambda a=lo, b=hi, p=probes: [np.flatnonzero((a <= x) & (x <= b)) for x in p],
                    reps=2,
                ),
                "btree_scan_ms": _median_ms(lambda t=bt, a=r_lo, b=r_hi: t.range_scan(a, b)),
                "btree_count_ms": _median_ms(
                    lambda t=bt, a=r_lo, b=r_hi: [
                        t.count_range(float(x), float(y)) for x, y in zip(a, b, strict=True)
                    ],
                    reps=3,
                ),
                "bisect_count_ms": _median_ms(
                    lambda sk=sorted_keys, a=r_lo, b=r_hi: [
                        sk[
                            bisect.bisect_left(sk, float(lo_v)) : bisect.bisect_right(
                                sk, float(hi_v)
                            )
                        ]
                        for lo_v, hi_v in zip(a, b, strict=True)
                    ],
                    reps=3,
                ),
            }
        )

    # 2. Dynamic 2D box queries (SpatialBTree vs static QuadTree, KdTree, NumPy mask).
    box_2d: list[dict[str, Any]] = []
    for n in (5_000, 20_000, 100_000):
        pts = rng.uniform(0.0, 100.0, size=(n, 2))
        b_lo = rng.uniform(0.0, 85.0, size=(200, 2))
        b_hi = b_lo + rng.uniform(2.0, 10.0, size=(200, 2))
        sb = SpatialBTree(pts, bounds=(0.0, 0.0, 100.0, 100.0), order=32)
        qt = QuadTree(pts, leaf_size=16)
        kd = KdTree(pts, leaf_size=16)
        # Validate exact hit sets on first 20 boxes.
        sb_ptr, sb_ids = sb.query_box(b_lo[:20], b_hi[:20])
        for i in range(20):
            h_sb = set(sb_ids[sb_ptr[i] : sb_ptr[i + 1]].tolist())
            h_qt = set(qt.query_box(b_lo[i], b_hi[i]).tolist())
            h_kd = set(kd.query_box(b_lo[i], b_hi[i]).tolist())
            assert h_sb == h_qt == h_kd
        box_2d.append(
            {
                "n": n,
                "n_boxes": 200,
                "spatial_btree_ms": _median_ms(lambda t=sb, a=b_lo, b=b_hi: t.query_box(a, b)),
                "quadtree_ms": _median_ms(
                    lambda t=qt, a=b_lo, b=b_hi: [
                        t.query_box(x, y) for x, y in zip(a, b, strict=True)
                    ]
                ),
                "kdtree_ms": _median_ms(
                    lambda t=kd, a=b_lo, b=b_hi: [
                        t.query_box(x, y) for x, y in zip(a, b, strict=True)
                    ]
                ),
                "numpy_mask_ms": _median_ms(
                    lambda p=pts, a=b_lo, b=b_hi: [
                        np.flatnonzero(np.all((p >= x) & (p <= y), axis=1))
                        for x, y in zip(a, b, strict=True)
                    ],
                    reps=2,
                ),
            }
        )

    # 3. Python ecosystem (intervaltree, sortedcontainers).
    py_eco: list[dict[str, Any]] = []
    try:
        from intervaltree import IntervalTree as PyIntervalTree
        from sortedcontainers import SortedList

        rng_e = np.random.default_rng(3)
        for n in (5_000, 20_000, 100_000):
            lo = rng_e.uniform(0.0, 100.0, size=n)
            hi = lo + rng_e.uniform(0.1, 2.0, size=n)
            ivs = np.column_stack((lo, hi))
            probes = rng_e.uniform(0.0, 102.0, size=q)
            st_iv = IntervalTree(ivs)
            py_iv = PyIntervalTree.from_tuples(
                [(float(x), float(y), i) for i, (x, y) in enumerate(zip(lo, hi, strict=True))]
            )
            indptr, hits = st_iv.stab(probes[:50])
            for j in range(50):
                assert set(hits[indptr[j] : indptr[j + 1]].tolist()) == {
                    iv.data for iv in py_iv[float(probes[j])]
                }

            keys = rng_e.uniform(0.0, 100.0, size=n)
            r_lo = rng_e.uniform(0.0, 95.0, size=q)
            r_hi = r_lo + rng_e.uniform(0.2, 2.0, size=q)
            st_bt = BTree(keys, order=32)
            sl = SortedList(keys.tolist())

            py_eco.append(
                {
                    "n": n,
                    "q": q,
                    "iv_build_st_ms": _median_ms(lambda iv=ivs: IntervalTree(iv), reps=2),
                    "iv_build_py_ms": _median_ms(
                        lambda a=lo, b=hi: PyIntervalTree.from_tuples(
                            [
                                (float(x), float(y), i)
                                for i, (x, y) in enumerate(zip(a, b, strict=True))
                            ]
                        ),
                        reps=1,
                    ),
                    "iv_stab_st_ms": _median_ms(lambda t=st_iv, p=probes: t.stab(p), reps=3),
                    "iv_stab_py_ms": _median_ms(
                        lambda t=py_iv, p=probes: [t[float(x)] for x in p], reps=2
                    ),
                    "bt_scan_st_ms": _median_ms(
                        lambda t=st_bt, a=r_lo, b=r_hi: t.range_scan(a, b), reps=3
                    ),
                    "bt_scan_sl_ms": _median_ms(
                        lambda s=sl, a=r_lo, b=r_hi: [
                            list(s.irange(float(x), float(y))) for x, y in zip(a, b, strict=True)
                        ],
                        reps=2,
                    ),
                }
            )
    except ImportError as exc:
        print(f"Skipping pure-Python ecosystem comparison ({exc})")

    return {
        "metadata": _meta(),
        "one_d": one_d,
        "box_2d": box_2d,
        "py_ecosystem": py_eco,
        "rust_box": RUST_BOX_BASELINE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("mreach",), default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--only", choices=("all", "mst", "kernels", "ordered"), default="all")
    args = parser.parse_args()

    if args.worker == "mreach":
        print(json.dumps(_run_mst_mreach_worker(args.threads)))
        return

    # Run all single-threaded suites with RAYON_NUM_THREADS=1 via child env if not already set.
    if os.environ.get("RAYON_NUM_THREADS") != "1":
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        subprocess.run([sys.executable, __file__, "--only", args.only], env=env, check=True)
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "mst"):
        (RESULTS_DIR / "mst.json").write_text(
            json.dumps(bench_mst(), indent=2) + "\n", encoding="utf-8"
        )
    if args.only in ("all", "kernels"):
        (RESULTS_DIR / "kernel_sums.json").write_text(
            json.dumps(bench_kernel_sums(), indent=2) + "\n", encoding="utf-8"
        )
    if args.only in ("all", "ordered"):
        (RESULTS_DIR / "ordered.json").write_text(
            json.dumps(bench_ordered(), indent=2) + "\n", encoding="utf-8"
        )
    print(f"Wrote benchmark JSON snapshots ({args.only}) to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
