"""Comprehensive proximity search benchmark & memray profiling harness.

Generates `benchmarks/results/proximity.json`, the single source of truth rendered by
`docs/benchmarks/proximity.md`.

Run in an isolated environment without modifying `pyproject.toml`:

    uv run --no-project --with-editable . --with scipy --with pykdtree \\
        --with scikit-learn --with pykeops --with pynndescent --with memray \\
        python benchmarks/bench_proximity.py
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from spatial_trees import (
    CoverTree,
    GreedyTree,
    KdTree,
    NNDescent,
    QuadTree,
    SplitTree,
    has_parallel,
)

DEFAULT_OUT = Path("benchmarks/results/proximity.json")

# Verified pure-Rust crate timings (n=10,000 uniform, m=512, k=10, f64, 1T).
RUST_CRATES_BASELINE: list[dict[str, Any]] = [
    {
        "d": 2,
        "spatial_trees": {"build_ms": 1.19, "query_ms": 0.59},
        "kiddo": {"build_ms": 0.28, "query_ms": 0.45},
        "rstar": {"build_ms": 0.94, "query_ms": 0.59},
    },
    {
        "d": 3,
        "spatial_trees": {"build_ms": 1.49, "query_ms": 0.85},
        "kiddo": {"build_ms": 0.29, "query_ms": 0.67},
        "rstar": {"build_ms": 1.75, "query_ms": 1.12},
    },
    {
        "d": 8,
        "spatial_trees": {"build_ms": 2.11, "query_ms": 5.67},
        "kiddo": {"build_ms": 0.48, "query_ms": 6.30},
        "rstar": {"build_ms": 3.55, "query_ms": 33.40},
    },
]


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _time_stats(fn: Callable[[], object], *, reps: int = 5, warmup: int = 1) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_ms": round(float(med), 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "min_ms": round(float(arr.min()), 4),
    }


def _clustered_pair(
    rng: np.random.Generator,
    n: int,
    m: int,
    d: int,
    *,
    centers: int = 12,
    sigma: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample reference and query points from the same Gaussian mixture."""
    means = rng.uniform(-10.0, 10.0, size=(centers, d))
    p_lbl = rng.integers(0, centers, size=n)
    q_lbl = rng.integers(0, centers, size=m)
    pts = np.ascontiguousarray(means[p_lbl] + rng.normal(0.0, sigma, size=(n, d)), dtype=np.float64)
    qs = np.ascontiguousarray(means[q_lbl] + rng.normal(0.0, sigma, size=(m, d)), dtype=np.float64)
    return pts, qs


def _uniform_pair(
    rng: np.random.Generator,
    n: int,
    m: int,
    d: int,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(n, d)), dtype=np.float64)
    qs = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(m, d)), dtype=np.float64)
    return pts, qs


def _torus_pair(
    rng: np.random.Generator,
    n: int,
    m: int,
    d: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample reference and query points on the same rotated 2D torus in R^d."""
    q_mat, _ = np.linalg.qr(rng.normal(size=(d, 3)))

    def _sample(count: int) -> np.ndarray:
        u = rng.uniform(0.0, 2.0 * math.pi, size=count)
        v = rng.uniform(0.0, 2.0 * math.pi, size=count)
        low = np.column_stack(
            [(3.0 + np.cos(v)) * np.cos(u), (3.0 + np.cos(v)) * np.sin(u), np.sin(v)]
        )
        return np.ascontiguousarray(low @ q_mat.T, dtype=np.float64)

    return _sample(n), _sample(m)


def _anisotropic_pair(
    rng: np.random.Generator,
    n: int,
    m: int,
    d: int,
) -> tuple[np.ndarray, np.ndarray]:
    scales = np.geomspace(1.0, 1000.0, num=d)
    centers = 8
    means = rng.uniform(-1.0, 1.0, size=(centers, d)) * scales

    def _sample(count: int) -> np.ndarray:
        labels = rng.integers(0, centers, size=count)
        pts = means[labels] + rng.normal(0.0, 0.05, size=(count, d)) * scales
        tail = rng.exponential(scale=12.0, size=max(1, count // 10))
        pts[: tail.size, 0] += tail * scales[0] * 0.2
        return np.ascontiguousarray(pts, dtype=np.float64)

    return _sample(n), _sample(m)


def _recall_at_k(approx_idx: np.ndarray, exact_idx: np.ndarray) -> float:
    m, k = exact_idx.shape
    hits = 0
    for i in range(m):
        hits += len(set(approx_idx[i].tolist()) & set(exact_idx[i].tolist()))
    return float(hits) / float(m * k)


def _assert_exact_knn(
    got_idx: np.ndarray,
    got_dist: np.ndarray,
    ref_idx: np.ndarray,
    ref_dist: np.ndarray,
    label: str,
) -> None:
    if not np.allclose(got_dist, ref_dist, atol=1e-10, rtol=1e-10):
        max_err = float(np.max(np.abs(got_dist - ref_dist)))
        raise AssertionError(f"{label}: k-NN distance mismatch (max_err={max_err:.3e})")
    if not np.array_equal(got_idx, ref_idx):
        # Allow index tie swaps only when distances are identical within tolerance.
        diffs = np.argwhere(got_idx != ref_idx)
        for r, c in diffs:
            if abs(float(got_dist[r, c]) - float(ref_dist[r, c])) > 1e-11:
                raise AssertionError(f"{label}: k-NN index mismatch at ({r}, {c})")


def _load_optional_libs() -> dict[str, Any]:
    libs: dict[str, Any] = {}
    try:
        from scipy.spatial import cKDTree
        from scipy.spatial.distance import cdist

        libs["cKDTree"] = cKDTree
        libs["cdist"] = cdist
    except ImportError:
        pass
    try:
        from pykdtree.kdtree import KDTree as PyKDTree

        libs["PyKDTree"] = PyKDTree
    except ImportError:
        pass
    try:
        from sklearn.neighbors import BallTree as SkBallTree
        from sklearn.neighbors import KDTree as SkKDTree

        libs["SkKDTree"] = SkKDTree
        libs["SkBallTree"] = SkBallTree
    except ImportError:
        pass
    try:
        import keopscore

        flags = keopscore.config.get_cpp_flags().replace("-Xpreprocessor -fopenmp", "")
        keopscore.config.cpp_flags = flags
        from pykeops.numpy import LazyTensor

        libs["LazyTensor"] = LazyTensor
    except Exception:
        pass
    try:
        import pynndescent

        libs["PyNNDescent"] = pynndescent.NNDescent
    except Exception:
        pass
    return libs


def _keops_knn_fn(
    lazy_cls: Any,
    pts: np.ndarray,
    qs: np.ndarray,
    k: int,
) -> Callable[[], np.ndarray]:
    def _run() -> np.ndarray:
        qi = lazy_cls(qs[:, None, :])
        pj = lazy_cls(pts[None, :, :])
        return ((qi - pj) ** 2).sum(-1).argKmin(k, dim=1)

    return _run


def _bench_exact_suite_1t() -> dict[str, Any]:
    """Run all 5 single-threaded exact k-NN dataset regimes."""
    libs = _load_optional_libs()
    c_kd = libs["cKDTree"]
    cdist = libs["cdist"]
    py_kd = libs.get("PyKDTree")
    sk_kd = libs.get("SkKDTree")
    sk_bt = libs.get("SkBallTree")
    lazy = libs.get("LazyTensor")

    def _run_euclid_grid(
        dims: tuple[int, ...],
        gen_pair: Callable[[np.random.Generator, int, int, int], tuple[np.ndarray, np.ndarray]],
        *,
        n: int,
        m: int,
        k: int,
        seed: int,
        include_split: bool = True,
        include_greedy: bool = True,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        rows: list[dict[str, Any]] = []
        for d in dims:
            pts, qs = gen_pair(rng, n, m, d)
            row: dict[str, Any] = {"d": d, "n": n, "m": m, "k": k, "methods": {}}

            # Reference via scipy.cKDTree (workers=1)
            sp_b = _time_stats(lambda p=pts: c_kd(p, leafsize=16), reps=5)
            sp_tree = c_kd(pts, leafsize=16)
            ref_d, ref_i = sp_tree.query(qs, k=k, workers=1)
            sp_q = _time_stats(lambda t=sp_tree, q=qs: t.query(q, k=k, workers=1), reps=5)
            row["methods"]["scipy_ckdtree"] = {
                "build_ms": sp_b["median_ms"],
                "query_ms": sp_q["median_ms"],
                "query_iqr_ms": sp_q["iqr_ms"],
            }

            # spatial_trees KdTree (veb)
            kd_b = _time_stats(lambda p=pts: KdTree(p, leaf_size=16, layout="veb"), reps=5)
            kd_tree = KdTree(pts, leaf_size=16, layout="veb")
            kd_res = kd_tree.query_knn(qs, k=k)
            _assert_exact_knn(kd_res.indices, kd_res.distances, ref_i, ref_d, f"KdTree d={d}")
            kd_q = _time_stats(lambda t=kd_tree, q=qs: t.query_knn(q, k=k), reps=5)
            row["methods"]["kdtree"] = {
                "build_ms": kd_b["median_ms"],
                "query_ms": kd_q["median_ms"],
                "query_iqr_ms": kd_q["iqr_ms"],
            }

            # spatial_trees SplitTree (veb)
            if include_split and d <= 16:
                st_b = _time_stats(lambda p=pts: SplitTree(p, layout="veb"), reps=3)
                st_tree = SplitTree(pts, layout="veb")
                st_res = st_tree.query_knn(qs, k=k)
                _assert_exact_knn(
                    st_res.indices, st_res.distances, ref_i, ref_d, f"SplitTree d={d}"
                )
                st_q = _time_stats(lambda t=st_tree, q=qs: t.query_knn(q, k=k), reps=5)
                row["methods"]["splittree"] = {
                    "build_ms": st_b["median_ms"],
                    "query_ms": st_q["median_ms"],
                    "query_iqr_ms": st_q["iqr_ms"],
                }

            # spatial_trees QuadTree (d == 2 only)
            if d == 2:
                qt_b = _time_stats(lambda p=pts: QuadTree(p, leaf_size=16), reps=5)
                qt_tree = QuadTree(pts, leaf_size=16)
                qt_res = qt_tree.query_knn(qs, k=k)
                _assert_exact_knn(qt_res.indices, qt_res.distances, ref_i, ref_d, "QuadTree d=2")
                qt_q = _time_stats(lambda t=qt_tree, q=qs: t.query_knn(q, k=k), reps=5)
                row["methods"]["quadtree"] = {
                    "build_ms": qt_b["median_ms"],
                    "query_ms": qt_q["median_ms"],
                    "query_iqr_ms": qt_q["iqr_ms"],
                }

            # spatial_trees CoverTree
            ct_reps = 3 if d <= 16 else 2
            ct_b = _time_stats(lambda p=pts: CoverTree(p, base=1.3), reps=ct_reps)
            ct_tree = CoverTree(pts, base=1.3)
            ct_res = ct_tree.query_knn(qs, k=k)
            _assert_exact_knn(ct_res.indices, ct_res.distances, ref_i, ref_d, f"CoverTree d={d}")
            ct_q = _time_stats(lambda t=ct_tree, q=qs: t.query_knn(q, k=k), reps=ct_reps)
            row["methods"]["covertree"] = {
                "build_ms": ct_b["median_ms"],
                "query_ms": ct_q["median_ms"],
                "query_iqr_ms": ct_q["iqr_ms"],
            }

            # spatial_trees GreedyTree
            if include_greedy:
                gt_reps = 2 if n >= 8_000 else 3
                gt_b = _time_stats(lambda p=pts: GreedyTree(p, layout="veb"), reps=gt_reps)
                gt_tree = GreedyTree(pts, layout="veb")
                gt_res = gt_tree.query_knn(qs, k=k)
                _assert_exact_knn(
                    gt_res.indices, gt_res.distances, ref_i, ref_d, f"GreedyTree d={d}"
                )
                gt_q = _time_stats(lambda t=gt_tree, q=qs: t.query_knn(q, k=k), reps=3)
                row["methods"]["greedytree"] = {
                    "build_ms": gt_b["median_ms"],
                    "query_ms": gt_q["median_ms"],
                    "query_iqr_ms": gt_q["iqr_ms"],
                }

            # pykdtree (1T via OMP_NUM_THREADS=1)
            if py_kd is not None:
                pk_b = _time_stats(lambda p=pts: py_kd(p, leafsize=16), reps=5)
                pk_tree = py_kd(pts, leafsize=16)
                pk_d, pk_i = pk_tree.query(qs, k=k)
                _assert_exact_knn(pk_i, pk_d, ref_i, ref_d, f"pykdtree d={d}")
                pk_q = _time_stats(lambda t=pk_tree, q=qs: t.query(q, k=k), reps=5)
                row["methods"]["pykdtree"] = {
                    "build_ms": pk_b["median_ms"],
                    "query_ms": pk_q["median_ms"],
                    "query_iqr_ms": pk_q["iqr_ms"],
                }

            # scikit-learn KDTree & BallTree
            if sk_kd is not None and d <= 16:
                sk_b = _time_stats(lambda p=pts: sk_kd(p, leaf_size=16), reps=5)
                sk_tree = sk_kd(pts, leaf_size=16)
                sk_d, sk_i = sk_tree.query(qs, k=k)
                _assert_exact_knn(sk_i, sk_d, ref_i, ref_d, f"sklearn.KDTree d={d}")
                sk_q = _time_stats(lambda t=sk_tree, q=qs: t.query(q, k=k), reps=5)
                row["methods"]["sklearn_kdtree"] = {
                    "build_ms": sk_b["median_ms"],
                    "query_ms": sk_q["median_ms"],
                    "query_iqr_ms": sk_q["iqr_ms"],
                }

            if sk_bt is not None:
                sb_b = _time_stats(lambda p=pts: sk_bt(p, leaf_size=16), reps=3)
                sb_tree = sk_bt(pts, leaf_size=16)
                sb_d, sb_i = sb_tree.query(qs, k=k)
                _assert_exact_knn(sb_i, sb_d, ref_i, ref_d, f"sklearn.BallTree d={d}")
                sb_q = _time_stats(lambda t=sb_tree, q=qs: t.query(q, k=k), reps=3)
                row["methods"]["sklearn_balltree"] = {
                    "build_ms": sb_b["median_ms"],
                    "query_ms": sb_q["median_ms"],
                    "query_iqr_ms": sb_q["iqr_ms"],
                }

            # PyKeOps CPU exact
            if lazy is not None:
                keops_fn = _keops_knn_fn(lazy, pts, qs, k)
                ke_i = keops_fn()
                if not np.array_equal(ke_i, ref_i):
                    raise AssertionError(f"PyKeOps mismatch at d={d}")
                ke_q = _time_stats(keops_fn, reps=3)
                row["methods"]["pykeops"] = {
                    "build_ms": 0.0,
                    "query_ms": ke_q["median_ms"],
                    "query_iqr_ms": ke_q["iqr_ms"],
                }

            # NumPy / SciPy cdist brute force
            bf_q = _time_stats(
                lambda p=pts, q=qs: np.argpartition(cdist(q, p), k, axis=1)[:, :k],
                reps=3,
            )
            row["methods"]["numpy_brute"] = {
                "build_ms": 0.0,
                "query_ms": bf_q["median_ms"],
                "query_iqr_ms": bf_q["iqr_ms"],
            }
            rows.append(row)
            print(f"  [exact] d={d:3d} done (kdtree={kd_q['median_ms']:.2f}ms)", flush=True)
        return rows

    print("=== [1T] Clustered (d=2..16) ===", flush=True)
    exact_clustered = _run_euclid_grid(
        (2, 3, 4, 6, 8, 12, 16), _clustered_pair, n=10_000, m=512, k=10, seed=1
    )

    print("=== [1T] Uniform (d=2..16) ===", flush=True)
    exact_uniform = _run_euclid_grid(
        (2, 3, 4, 6, 8, 12, 16), _uniform_pair, n=10_000, m=512, k=10, seed=2
    )

    print("=== [1T] Embedded 2D Torus (d=20..100) ===", flush=True)
    exact_torus = _run_euclid_grid(
        (20, 40, 64, 100), _torus_pair, n=4_000, m=256, k=10, seed=3, include_split=False
    )

    print("=== [1T] Anisotropic & Skewed (d=4, 8) ===", flush=True)
    rng_a = np.random.default_rng(4)
    exact_aniso: list[dict[str, Any]] = []
    for d in (4, 8):
        pts, qs = _anisotropic_pair(rng_a, 10_000, 512, d)
        sp_tree = c_kd(pts, leafsize=16)
        ref_d, ref_i = sp_tree.query(qs, k=10, workers=1)
        row_a: dict[str, Any] = {"d": d, "n": 10_000, "m": 512, "k": 10, "methods": {}}

        specs_a: list[tuple[str, Callable[[], Any]]] = [
            (
                "kdtree_sliding",
                lambda p=pts: KdTree(p, leaf_size=16, split_rule="sliding_midpoint"),
            ),
            ("kdtree_median", lambda p=pts: KdTree(p, leaf_size=16, split_rule="median")),
            ("splittree", lambda p=pts: SplitTree(p)),
            ("covertree", lambda p=pts: CoverTree(p, base=1.3)),
            ("greedytree", lambda p=pts: GreedyTree(p)),
        ]
        for key, builder in specs_a:
            b_st = _time_stats(builder, reps=3)
            tree = builder()
            res = tree.query_knn(qs, k=10)
            _assert_exact_knn(res.indices, res.distances, ref_i, ref_d, f"aniso {key} d={d}")
            q_st = _time_stats(lambda t=tree, q=qs: t.query_knn(q, k=10), reps=5)
            row_a["methods"][key] = {
                "build_ms": b_st["median_ms"],
                "query_ms": q_st["median_ms"],
                "query_iqr_ms": q_st["iqr_ms"],
                "height": int(tree.height),
            }

        sp_b = _time_stats(lambda p=pts: c_kd(p, leafsize=16), reps=5)
        sp_q = _time_stats(lambda t=sp_tree, q=qs: t.query(q, k=10, workers=1), reps=5)
        row_a["methods"]["scipy_ckdtree"] = {
            "build_ms": sp_b["median_ms"],
            "query_ms": sp_q["median_ms"],
            "query_iqr_ms": sp_q["iqr_ms"],
        }
        if sk_kd is not None:
            sk_b = _time_stats(lambda p=pts: sk_kd(p, leaf_size=16), reps=5)
            sk_t = sk_kd(pts, leaf_size=16)
            sk_d, sk_i = sk_t.query(qs, k=10)
            _assert_exact_knn(sk_i, sk_d, ref_i, ref_d, f"aniso sklearn_kd d={d}")
            sk_q = _time_stats(lambda t=sk_t, q=qs: t.query(q, k=10), reps=5)
            row_a["methods"]["sklearn_kdtree"] = {
                "build_ms": sk_b["median_ms"],
                "query_ms": sk_q["median_ms"],
                "query_iqr_ms": sk_q["iqr_ms"],
            }
        exact_aniso.append(row_a)
        print(f"  [aniso] d={d} done", flush=True)

    print("=== [1T] Non-Lp Metric Spaces ===", flush=True)
    rng_m = np.random.default_rng(5)
    geo_p = np.column_stack([rng_m.uniform(-1.5, 1.5, 4_000), rng_m.uniform(-3.1, 3.1, 4_000)])
    geo_q = np.column_stack([rng_m.uniform(-1.5, 1.5, 256), rng_m.uniform(-3.1, 3.1, 256)])
    can_p = rng_m.uniform(-5.0, 5.0, size=(4_000, 4))
    can_q = rng_m.uniform(-5.0, 5.0, size=(256, 4))
    cos_p = rng_m.normal(size=(4_000, 16))
    cos_p /= np.linalg.norm(cos_p, axis=1, keepdims=True)
    cos_q = rng_m.normal(size=(256, 16))
    cos_q /= np.linalg.norm(cos_q, axis=1, keepdims=True)
    simp_p = rng_m.dirichlet(np.ones(10), size=4_000)
    simp_q = rng_m.dirichlet(np.ones(10), size=256)

    non_lp_specs: tuple[tuple[str, str, np.ndarray, np.ndarray, str | None], ...] = (
        ("haversine", "S²", geo_p, geo_q, "haversine"),
        ("canberra", "ℝ⁴", can_p, can_q, "canberra"),
        ("cosine", "S¹⁵", cos_p, cos_q, None),
        ("hellinger", "Δ⁹", simp_p, simp_q, None),
        ("jensen_shannon", "Δ⁹", simp_p, simp_q, None),
    )
    exact_non_lp: list[dict[str, Any]] = []
    for name, domain, p_arr, q_arr, sk_name in non_lp_specs:
        ct_b = _time_stats(lambda p=p_arr, m=name: CoverTree(p, metric=m), reps=3)
        ct = CoverTree(p_arr, metric=name)
        r_ct = ct.query_knn(q_arr, k=10)
        ct_q = _time_stats(lambda t=ct, q=q_arr: t.query_knn(q, k=10), reps=3)

        gt_b = _time_stats(lambda p=p_arr, m=name: GreedyTree(p, metric=m), reps=2)
        gt = GreedyTree(p_arr, metric=name)
        r_gt = gt.query_knn(q_arr, k=10)
        _assert_exact_knn(r_gt.indices, r_gt.distances, r_ct.indices, r_ct.distances, name)
        gt_q = _time_stats(lambda t=gt, q=q_arr: t.query_knn(q, k=10), reps=3)

        methods_m: dict[str, Any] = {
            "covertree": {
                "build_ms": ct_b["median_ms"],
                "query_ms": ct_q["median_ms"],
                "query_iqr_ms": ct_q["iqr_ms"],
            },
            "greedytree": {
                "build_ms": gt_b["median_ms"],
                "query_ms": gt_q["median_ms"],
                "query_iqr_ms": gt_q["iqr_ms"],
            },
        }
        if sk_bt is not None and sk_name is not None:
            sb_b = _time_stats(
                lambda p=p_arr, sm=sk_name: sk_bt(p, metric=sm, leaf_size=16), reps=3
            )
            sb = sk_bt(p_arr, metric=sk_name, leaf_size=16)
            sb_d, sb_i = sb.query(q_arr, k=10)
            _assert_exact_knn(r_ct.indices, r_ct.distances, sb_i, sb_d, f"{name} vs sklearn")
            sb_q = _time_stats(lambda t=sb, q=q_arr: t.query(q, k=10), reps=3)
            methods_m["sklearn_balltree"] = {
                "build_ms": sb_b["median_ms"],
                "query_ms": sb_q["median_ms"],
                "query_iqr_ms": sb_q["iqr_ms"],
            }
        exact_non_lp.append(
            {"metric": name, "domain": domain, "n": 4_000, "m": 256, "k": 10, "methods": methods_m}
        )
        print(f"  [non-lp] {name} done", flush=True)

    return {
        "exact_clustered": exact_clustered,
        "exact_uniform": exact_uniform,
        "exact_torus": exact_torus,
        "exact_anisotropic": exact_aniso,
        "exact_non_lp": exact_non_lp,
    }


def _bench_radius_and_layout_1t() -> dict[str, Any]:
    """Run fixed-radius (eps-ball), count_radius, and layout/leaf_size sweeps (1T)."""
    libs = _load_optional_libs()
    c_kd = libs["cKDTree"]
    sk_bt = libs.get("SkBallTree")

    print("=== [1T] Fixed-Radius & count_radius ===", flush=True)
    rng = np.random.default_rng(6)
    radius_rows: list[dict[str, Any]] = []
    for d in (2, 3, 6):
        pts, qs = _clustered_pair(rng, 10_000, 512, d)
        kd = KdTree(pts, leaf_size=16, layout="veb")
        # Calibrate radius to median 20th-NN distance so mean neighborhood size ~20.
        r_cal = float(np.median(kd.query_knn(qs, k=20).distances[:, -1]))

        sp = c_kd(pts, leafsize=16)
        ref_lists = sp.query_ball_point(qs, r=r_cal, workers=1)
        mean_deg = float(np.mean([len(lst) for lst in ref_lists]))

        rg_kd = kd.query_radius(qs, radius=r_cal)
        cnt_kd = kd.count_radius(qs, radius=r_cal)
        for j, ref in enumerate(ref_lists):
            got_idx, _ = rg_kd.row(j)
            if set(got_idx.tolist()) != set(ref):
                raise AssertionError(f"KdTree radius mismatch at d={d}, q={j}")
            if int(cnt_kd[j]) != len(ref):
                raise AssertionError(f"KdTree count_radius mismatch at d={d}, q={j}")

        methods: dict[str, Any] = {
            "kdtree_radius": _time_stats(lambda t=kd, q=qs, r=r_cal: t.query_radius(q, r), reps=5),
            "kdtree_count": _time_stats(lambda t=kd, q=qs, r=r_cal: t.count_radius(q, r), reps=5),
            "scipy_ball": _time_stats(
                lambda t=sp, q=qs, r=r_cal: t.query_ball_point(q, r=r, workers=1), reps=5
            ),
        }

        if d == 2:
            qt = QuadTree(pts, leaf_size=16)
            methods["quadtree_radius"] = _time_stats(
                lambda t=qt, q=qs, r=r_cal: t.query_radius(q, r), reps=5
            )

        st = SplitTree(pts, layout="veb")
        methods["splittree_radius"] = _time_stats(
            lambda t=st, q=qs, r=r_cal: t.query_radius(q, r), reps=5
        )
        ct = CoverTree(pts, base=1.3)
        methods["covertree_radius"] = _time_stats(
            lambda t=ct, q=qs, r=r_cal: t.query_radius(q, r), reps=3
        )
        gt = GreedyTree(pts, layout="veb")
        methods["greedytree_radius"] = _time_stats(
            lambda t=gt, q=qs, r=r_cal: t.query_radius(q, r), reps=3
        )
        if sk_bt is not None:
            sb = sk_bt(pts, leaf_size=16)
            methods["sklearn_ball_radius"] = _time_stats(
                lambda t=sb, q=qs, r=r_cal: t.query_radius(q, r=r), reps=5
            )

        radius_rows.append(
            {
                "d": d,
                "n": 10_000,
                "m": 512,
                "radius": round(r_cal, 4),
                "mean_neighbors": round(mean_deg, 1),
                "methods": {k_name: v["median_ms"] for k_name, v in methods.items()},
            }
        )
        print(f"  [radius] d={d} (r={r_cal:.3f}, deg={mean_deg:.1f}) done", flush=True)

    print("=== [1T] Layout & leaf_size Sensitivity ===", flush=True)
    rng_l = np.random.default_rng(7)
    pts_l, qs_l = _clustered_pair(rng_l, 64_000, 2_000, 3)
    layout_rows: list[dict[str, Any]] = []
    for ls in (4, 8, 16, 32, 64):
        entry: dict[str, Any] = {"leaf_size": ls, "n": 64_000, "m": 2_000, "d": 3, "layouts": {}}
        for lay in ("dfs", "bfs", "veb"):
            b_st = _time_stats(lambda lv=ls, ly=lay: KdTree(pts_l, leaf_size=lv, layout=ly), reps=3)
            tree = KdTree(pts_l, leaf_size=ls, layout=lay)
            q_st = _time_stats(lambda t=tree: t.query_knn(qs_l, k=10), reps=5)
            entry["layouts"][lay] = {
                "build_ms": b_st["median_ms"],
                "query_ms": q_st["median_ms"],
                "n_nodes": int(tree.n_nodes),
                "height": int(tree.height),
            }
        layout_rows.append(entry)
        print(f"  [layout] leaf_size={ls:2d} done", flush=True)

    return {"radius": radius_rows, "layout_leaf": layout_rows}


def _bench_threading_mode(mode: str) -> list[dict[str, Any]]:
    """Run threading benchmark in either 1T or MT subprocess."""
    libs = _load_optional_libs()
    c_kd = libs["cKDTree"]
    py_kd = libs.get("PyKDTree")
    workers = 1 if mode == "1T" else -1
    rng = np.random.default_rng(8)
    rows: list[dict[str, Any]] = []
    for d in (2, 3, 6, 8):
        pts, qs = _clustered_pair(rng, 25_000, 2_048, d)
        kd = KdTree(pts, leaf_size=16, layout="veb")
        ct = CoverTree(pts, base=1.3)
        gt = GreedyTree(pts, layout="veb")
        sp = c_kd(pts, leafsize=16)

        row: dict[str, Any] = {"d": d, "n": 25_000, "m": 2_048, "k": 16, "query_ms": {}}
        row["query_ms"]["kdtree"] = _time_stats(lambda t=kd, q=qs: t.query_knn(q, k=16), reps=5)[
            "median_ms"
        ]
        row["query_ms"]["covertree"] = _time_stats(lambda t=ct, q=qs: t.query_knn(q, k=16), reps=3)[
            "median_ms"
        ]
        row["query_ms"]["greedytree"] = _time_stats(
            lambda t=gt, q=qs: t.query_knn(q, k=16), reps=3
        )["median_ms"]
        row["query_ms"]["scipy_ckdtree"] = _time_stats(
            lambda t=sp, q=qs, w=workers: t.query(q, k=16, workers=w), reps=5
        )["median_ms"]
        if py_kd is not None:
            pk = py_kd(pts, leafsize=16)
            row["query_ms"]["pykdtree"] = _time_stats(lambda t=pk, q=qs: t.query(q, k=16), reps=5)[
                "median_ms"
            ]
        rows.append(row)
        print(f"  [threads:{mode}] d={d:2d} done", flush=True)
    return rows


def _bench_approx_1t() -> list[dict[str, Any]]:
    """Run high-dimensional approximate k-NN Recall@10 vs latency sweep (1T)."""
    libs = _load_optional_libs()
    c_kd = libs["cKDTree"]
    pynn_cls = libs.get("PyNNDescent")
    rng = np.random.default_rng(9)
    n, m, k = 10_000, 512, 10
    results: list[dict[str, Any]] = []

    print("=== [1T] High-D Approximate k-NN (d=32, 64, 128) ===", flush=True)
    for d in (32, 64, 128):
        pts, qs = _clustered_pair(rng, n, m, d, centers=24, sigma=1.2)

        # Ground truth via exact KdTree
        kd_b = _time_stats(lambda p=pts: KdTree(p, leaf_size=16, layout="veb"), reps=3)
        kd = KdTree(pts, leaf_size=16, layout="veb")
        gt_res = kd.query_knn(qs, k=k)
        exact_idx = gt_res.indices
        kd_exact_q = _time_stats(lambda t=kd, q=qs: t.query_knn(q, k=k), reps=3)

        sp = c_kd(pts, leafsize=16)
        sp_exact_q = _time_stats(lambda t=sp, q=qs: t.query(q, k=k, workers=1), reps=3)

        # NNDescent build & epsilon sweep
        nnd_b = _time_stats(lambda p=pts: NNDescent(p, n_neighbors=15, seed=42), reps=2)
        nnd = NNDescent(pts, n_neighbors=15, seed=42)
        nnd_points: list[dict[str, Any]] = []
        for eps in (0.0, 0.05, 0.1, 0.2, 0.35):
            r = nnd.query_knn(qs, k=k, epsilon=eps)
            rec = _recall_at_k(r.indices, exact_idx)
            q_st = _time_stats(lambda t=nnd, q=qs, e=eps: t.query_knn(q, k=k, epsilon=e), reps=5)
            nnd_points.append(
                {
                    "param": f"ε={eps:g}",
                    "epsilon": eps,
                    "query_ms": q_st["median_ms"],
                    "recall": round(rec, 4),
                }
            )

        # KdTree (1+eps)-NN sweep
        kd_eps_points: list[dict[str, Any]] = []
        for eps in (0.0, 0.2, 0.5, 1.0):
            r = kd.query_knn(qs, k=k, eps=eps)
            rec = _recall_at_k(r.indices, exact_idx)
            q_st = _time_stats(lambda t=kd, q=qs, e=eps: t.query_knn(q, k=k, eps=e), reps=3)
            kd_eps_points.append(
                {
                    "param": f"ε={eps:g}",
                    "eps": eps,
                    "query_ms": q_st["median_ms"],
                    "recall": round(rec, 4),
                }
            )

        # GreedyTree (1+eps)-NN sweep
        gt_b = _time_stats(lambda p=pts: GreedyTree(p, layout="veb"), reps=2)
        gt = GreedyTree(pts, layout="veb")
        gt_eps_points: list[dict[str, Any]] = []
        for eps in (0.0, 0.1, 0.25, 0.5):
            r = gt.query_knn(qs, k=k, eps=eps)
            rec = _recall_at_k(r.indices, exact_idx)
            q_st = _time_stats(lambda t=gt, q=qs, e=eps: t.query_knn(q, k=k, eps=e), reps=3)
            gt_eps_points.append(
                {
                    "param": f"ε={eps:g}",
                    "eps": eps,
                    "query_ms": q_st["median_ms"],
                    "recall": round(rec, 4),
                }
            )

        entry: dict[str, Any] = {
            "d": d,
            "n": n,
            "m": m,
            "k": k,
            "exact_ref": {
                "kdtree_build_ms": kd_b["median_ms"],
                "kdtree_query_ms": kd_exact_q["median_ms"],
                "scipy_query_ms": sp_exact_q["median_ms"],
            },
            "series": {
                "nn_descent": {"build_ms": nnd_b["median_ms"], "points": nnd_points},
                "kdtree_eps": {"build_ms": kd_b["median_ms"], "points": kd_eps_points},
                "greedytree_eps": {"build_ms": gt_b["median_ms"], "points": gt_eps_points},
            },
        }

        if pynn_cls is not None:
            # Warmup Numba JIT before timing PyNNDescent.
            _warm = pynn_cls(pts[:400], n_neighbors=15, random_state=42)
            _warm.query(qs[:16], k=k, epsilon=0.1)
            pn_b = _time_stats(
                lambda p=pts: pynn_cls(p, n_neighbors=15, random_state=42), reps=1, warmup=1
            )
            pn = pynn_cls(pts, n_neighbors=15, random_state=42)
            pn_points: list[dict[str, Any]] = []
            for eps in (0.05, 0.1, 0.2):
                pn_idx, _ = pn.query(qs, k=k, epsilon=eps)
                rec = _recall_at_k(pn_idx, exact_idx)
                q_st = _time_stats(
                    lambda t=pn, q=qs, e=eps: t.query(q, k=k, epsilon=e), reps=3, warmup=1
                )
                pn_points.append(
                    {
                        "param": f"ε={eps:g}",
                        "epsilon": eps,
                        "query_ms": q_st["median_ms"],
                        "recall": round(rec, 4),
                    }
                )
            entry["series"]["pynndescent"] = {"build_ms": pn_b["median_ms"], "points": pn_points}

        results.append(entry)
        print(f"  [approx] d={d:3d} done (nnd_b={nnd_b['median_ms']:.1f}ms)", flush=True)
    return results


def _memray_worker(regime: str, lib: str) -> dict[str, Any]:
    """Measure isolated retained heap, peak build heap (memray), and query time."""
    import memray

    specs = {
        "2d_50k": (2, 50_000, 1_024, 10),
        "3d_50k": (3, 50_000, 1_024, 10),
        "16d_20k": (16, 20_000, 512, 10),
    }
    d, n, m, k = specs[regime]
    rng = np.random.default_rng(100 + d)
    pts, qs = _clustered_pair(rng, n, m, d, centers=16 if d >= 16 else 12)

    libs = _load_optional_libs()
    builder_map: dict[str, tuple[Callable[[], Any], Callable[[Any], Any]]] = {
        "kdtree": (
            lambda: KdTree(pts, leaf_size=16, layout="veb"),
            lambda t: t.query_knn(qs, k=k),
        ),
        "splittree": (
            lambda: SplitTree(pts, layout="veb"),
            lambda t: t.query_knn(qs, k=k),
        ),
        "quadtree": (
            lambda: QuadTree(pts, leaf_size=16),
            lambda t: t.query_knn(qs, k=k),
        ),
        "covertree": (
            lambda: CoverTree(pts, base=1.3),
            lambda t: t.query_knn(qs, k=k),
        ),
        "greedytree": (
            lambda: GreedyTree(pts, layout="veb"),
            lambda t: t.query_knn(qs, k=k),
        ),
        "nn_descent": (
            lambda: NNDescent(pts, n_neighbors=15, seed=42),
            lambda t: t.query_knn(qs, k=k, epsilon=0.1),
        ),
    }
    if "cKDTree" in libs:
        c_kd = libs["cKDTree"]
        builder_map["scipy_ckdtree"] = (
            lambda: c_kd(pts, leafsize=16),
            lambda t: t.query(qs, k=k, workers=1),
        )
    if "PyKDTree" in libs:
        py_kd = libs["PyKDTree"]
        builder_map["pykdtree"] = (
            lambda: py_kd(pts, leafsize=16),
            lambda t: t.query(qs, k=k),
        )
    if "SkKDTree" in libs:
        sk_kd = libs["SkKDTree"]
        builder_map["sklearn_kdtree"] = (
            lambda: sk_kd(pts, leaf_size=16),
            lambda t: t.query(qs, k=k),
        )
    if "SkBallTree" in libs:
        sk_bt = libs["SkBallTree"]
        builder_map["sklearn_balltree"] = (
            lambda: sk_bt(pts, leaf_size=16),
            lambda t: t.query(qs, k=k),
        )
    if "PyNNDescent" in libs:
        pynn = libs["PyNNDescent"]
        # Trigger Numba JIT before entering memray tracker so compiler tables aren't counted.
        if lib == "pynndescent":
            _w = pynn(pts[:300], n_neighbors=15, random_state=42)
            _w.query(qs[:8], k=k, epsilon=0.1)
            del _w
            gc.collect()
        builder_map["pynndescent"] = (
            lambda: pynn(pts, n_neighbors=15, random_state=42),
            lambda t: t.query(qs, k=k, epsilon=0.1),
        )

    if lib not in builder_map:
        return {"available": False}

    build_fn, query_fn = builder_map[lib]
    gc.collect()
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = Path(tmpdir) / "profile.bin"
        with memray.Tracker(bin_path, native_traces=False):
            idx_obj = build_fn()

        q_stats = _time_stats(lambda obj=idx_obj: query_fn(obj), reps=3)
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Keep idx_obj alive until after reader inspects retained allocations.
        with memray.FileReader(bin_path) as reader:
            meta = reader.metadata
            peak_bytes = int(meta.peak_memory)
            retained_bytes = int(sum(rec.size for rec in reader.get_leaked_allocation_records()))
        del idx_obj
        gc.collect()
        # Measure uninstrumented build latency outside memray.Tracker.
        b_stats = _time_stats(build_fn, reps=2, warmup=0)
        build_ms = b_stats["median_ms"]

    return {
        "available": True,
        "peak_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
        "retained_mb": round(retained_bytes / (1024.0 * 1024.0), 3),
        "bytes_per_point": round(retained_bytes / float(n), 1),
        "input_mb": round(pts.nbytes / (1024.0 * 1024.0), 3),
        "build_ms": round(build_ms, 2),
        "query_ms": q_stats["median_ms"],
        "rss_delta_mb": round(max(0, rss_after - rss_before) / (1024.0 * 1024.0), 3),
    }


def _run_subprocess_json(extra_args: list[str], env_overrides: dict[str, str]) -> Any:
    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [sys.executable, str(Path(__file__).resolve()), *extra_args]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("JSON_PAYLOAD:"):
            return json.loads(line.removeprefix("JSON_PAYLOAD:"))
    raise RuntimeError(f"Missing JSON_PAYLOAD from {cmd}\nstderr:\n{proc.stderr}")


def _orchestrate_all(sections: set[str], out_path: Path) -> None:
    one_thread_env = {
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
    }
    multi_thread_env = {
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for k_env in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        multi_thread_env.pop(k_env, None)

    data: dict[str, Any] = {}
    if out_path.exists() and sections != {"all"}:
        data = json.loads(out_path.read_text(encoding="utf-8"))

    data["metadata"] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "spatial_trees_parallel": bool(has_parallel()),
        "versions": {
            "spatial_trees": _pkg_version("spatial-trees"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "pykdtree": _pkg_version("pykdtree"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "pykeops": _pkg_version("pykeops"),
            "pynndescent": _pkg_version("pynndescent"),
            "memray": _pkg_version("memray"),
        },
    }
    data["rust_crates"] = RUST_CRATES_BASELINE

    if "all" in sections or "exact" in sections:
        exact_out = _run_subprocess_json(["--worker", "exact_1t"], one_thread_env)
        data.update(exact_out)

    if "all" in sections or "radius" in sections or "layout" in sections:
        rl_out = _run_subprocess_json(["--worker", "radius_layout_1t"], one_thread_env)
        data.update(rl_out)

    if "all" in sections or "threads" in sections:
        t_1t = _run_subprocess_json(["--worker", "threads_1t"], one_thread_env)
        # Ensure clean multi-thread env without 1T overrides
        mt_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"RAYON_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"}
        }
        cmd_mt = [sys.executable, str(Path(__file__).resolve()), "--worker", "threads_mt"]
        proc_mt = subprocess.run(cmd_mt, env=mt_env, capture_output=True, text=True, check=True)
        t_mt = None
        for line in reversed(proc_mt.stdout.splitlines()):
            if line.startswith("JSON_PAYLOAD:"):
                t_mt = json.loads(line.removeprefix("JSON_PAYLOAD:"))
                break
        if t_mt is None:
            raise RuntimeError(f"Missing threads_mt payload:\n{proc_mt.stderr}")
        merged: list[dict[str, Any]] = []
        for r1, rm in zip(t_1t, t_mt, strict=True):
            merged.append(
                {
                    "d": r1["d"],
                    "n": r1["n"],
                    "m": r1["m"],
                    "k": r1["k"],
                    "1T": r1["query_ms"],
                    "MT": rm["query_ms"],
                }
            )
        data["threading"] = merged

    if "all" in sections or "approx" in sections:
        data["approx_highd"] = _run_subprocess_json(["--worker", "approx_1t"], one_thread_env)

    if "all" in sections or "memory" in sections:
        print("=== [memray] Isolated Subprocess Heap Profiling ===", flush=True)
        mem_regimes: dict[str, tuple[str, int, int, tuple[str, ...]]] = {
            "2d_50k": (
                "2D Clustered (n=50,000)",
                2,
                50_000,
                (
                    "kdtree",
                    "quadtree",
                    "splittree",
                    "covertree",
                    "greedytree",
                    "nn_descent",
                    "scipy_ckdtree",
                    "pykdtree",
                    "sklearn_kdtree",
                    "sklearn_balltree",
                ),
            ),
            "3d_50k": (
                "3D Clustered (n=50,000)",
                3,
                50_000,
                (
                    "kdtree",
                    "splittree",
                    "covertree",
                    "greedytree",
                    "nn_descent",
                    "scipy_ckdtree",
                    "pykdtree",
                    "sklearn_kdtree",
                    "sklearn_balltree",
                ),
            ),
            "16d_20k": (
                "16D Clustered (n=20,000)",
                16,
                20_000,
                (
                    "kdtree",
                    "splittree",
                    "covertree",
                    "greedytree",
                    "nn_descent",
                    "scipy_ckdtree",
                    "pykdtree",
                    "sklearn_kdtree",
                    "sklearn_balltree",
                    "pynndescent",
                ),
            ),
        }
        mem_out: dict[str, Any] = {}
        for key, (label, d_val, n_val, lib_list) in mem_regimes.items():
            entry: dict[str, Any] = {"label": label, "d": d_val, "n": n_val, "methods": {}}
            for lib in lib_list:
                res = _run_subprocess_json(
                    ["--worker", f"memray:{key}:{lib}"],
                    one_thread_env,
                )
                if res.get("available"):
                    entry["methods"][lib] = res
                    print(
                        f"  [memray:{key}] {lib:16s} retained={res['retained_mb']:6.2f} MB "
                        f"({res['bytes_per_point']:6.1f} B/pt) peak={res['peak_mb']:6.2f} MB "
                        f"q={res['query_ms']:6.2f} ms",
                        flush=True,
                    )
            mem_out[key] = entry
        data["memory"] = mem_out

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote verified benchmark results to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Proximity search benchmark & memray suite")
    parser.add_argument(
        "--section",
        action="append",
        choices=("all", "exact", "radius", "layout", "threads", "approx", "memory"),
        help="Benchmark sections to execute (default: all)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path")
    parser.add_argument("--worker", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker is not None:
        if args.worker == "exact_1t":
            payload = _bench_exact_suite_1t()
        elif args.worker == "radius_layout_1t":
            payload = _bench_radius_and_layout_1t()
        elif args.worker == "threads_1t":
            payload = _bench_threading_mode("1T")
        elif args.worker == "threads_mt":
            payload = _bench_threading_mode("MT")
        elif args.worker == "approx_1t":
            payload = _bench_approx_1t()
        elif args.worker.startswith("memray:"):
            _, regime, lib = args.worker.split(":")
            payload = _memray_worker(regime, lib)
        else:
            raise SystemExit(f"Unknown worker mode: {args.worker}")
        print("JSON_PAYLOAD:" + json.dumps(payload), flush=True)
        return

    sections = set(args.section) if args.section else {"all"}
    _orchestrate_all(sections, args.out)


if __name__ == "__main__":
    main()
