"""Contains a fast (<60s) peak-memory, query, and overall baseline across all algorithms."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


# Configure thread environment before importing spatial_trees / NumPy BLAS.
def _preconfigure_threads(argv: list[str]) -> str:
    threads = "1"
    for i, arg in enumerate(argv):
        if arg == "--threads" and i + 1 < len(argv):
            threads = argv[i + 1]
        elif arg.startswith("--threads="):
            threads = arg.split("=", 1)[1]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if threads == "0" or threads.lower() == "all":
        os.environ.pop("RAYON_NUM_THREADS", None)
        return "all"
    os.environ["RAYON_NUM_THREADS"] = threads
    return threads


_THREAD_MODE = _preconfigure_threads(sys.argv[1:])

import numpy as np  # noqa: E402

from spatial_trees import (  # noqa: E402
    BTree,
    CoverTree,
    Gaussian,
    GreedyTree,
    IntervalTree,
    InverseSquare,
    KdTree,
    MutualReachability,
    NNDescent,
    QuadTree,
    SegmentTree,
    SpatialBTree,
    SplitTree,
    Wspd,
    __version__,
    dual_kernel_sum,
    dual_knn,
    dual_radius_graph,
    greedy_permutation,
    has_parallel,
    hilbert_decode,
    hilbert_encode,
    morton_decode,
    morton_encode,
    mst,
    prim_mst,
    union_area_2d,
    union_perimeter_2d,
)

DEFAULT_BASELINE = Path("benchmarks/results/baseline.json")
SUITES = ("proximity", "ann", "dual_tree", "mst", "wspd", "kernels", "ordered")


@dataclass(frozen=True)
class CaseSpec:
    """Specification for one algorithm benchmark case."""

    name: str
    suite: str
    workload: str
    n_points: int
    n_queries: int
    build_fn: Callable[[], Any] | None
    query_fn: Callable[[Any], Any]
    check_fn: Callable[[Any], None]
    build_reps: int = 5
    query_reps: int = 7


@dataclass(frozen=True)
class MemSample:
    """Peak and retained heap telemetry for one tracked execution."""

    peak_bytes: int
    retained_bytes: int
    allocs: int


def _has_memray() -> bool:
    try:
        import memray  # noqa: F401
    except ImportError:
        return False
    return True


def _track_memory(
    fn: Callable[[], Any],
    *,
    use_memray: bool,
    tmpdir: Path,
    tag: str,
) -> tuple[Any, MemSample]:
    gc.collect()
    if use_memray:
        import memray

        bin_path = tmpdir / f"{tag}.bin"
        if bin_path.exists():
            bin_path.unlink()
        try:
            with memray.Tracker(bin_path, native_traces=False):
                out = fn()
            with memray.FileReader(bin_path) as reader:
                meta = reader.metadata
                peak = int(meta.peak_memory)
                allocs = int(meta.total_allocations)
                retained = sum(
                    int(rec.size)
                    for rec in reader.get_leaked_allocation_records(merge_threads=True)
                )
        finally:
            if bin_path.exists():
                bin_path.unlink()
        return out, MemSample(peak_bytes=peak, retained_bytes=retained, allocs=allocs)

    tracemalloc.start()
    try:
        out = fn()
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, MemSample(peak_bytes=int(peak), retained_bytes=int(current), allocs=0)


def _median_iqr_ms(
    fn: Callable[[], Any],
    *,
    reps: int,
    warmup: int = 1,
) -> tuple[float, float, Any]:
    last: Any = None
    for _ in range(warmup):
        last = fn()
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        last = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return round(float(med), 4), round(float(q75 - q25), 4), last


def _clustered(
    rng: np.random.Generator,
    n: int,
    d: int,
    *,
    centers: int = 12,
    sigma: float = 0.8,
) -> np.ndarray:
    means = rng.uniform(-10.0, 10.0, size=(centers, d))
    labels = rng.integers(0, centers, size=n)
    pts = means[labels] + rng.normal(0.0, sigma, size=(n, d))
    return np.ascontiguousarray(pts, dtype=np.float64)


def _clustered_pair(
    rng: np.random.Generator,
    n: int,
    m: int,
    d: int,
    *,
    centers: int = 12,
    sigma: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    means = rng.uniform(-10.0, 10.0, size=(centers, d))
    p_lbl = rng.integers(0, centers, size=n)
    q_lbl = rng.integers(0, centers, size=m)
    pts = np.ascontiguousarray(means[p_lbl] + rng.normal(0.0, sigma, size=(n, d)), dtype=np.float64)
    qs = np.ascontiguousarray(means[q_lbl] + rng.normal(0.0, sigma, size=(m, d)), dtype=np.float64)
    return pts, qs


def _torus_pair(rng: np.random.Generator, n: int, m: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    q_mat, _ = np.linalg.qr(rng.normal(size=(d, 3)))

    def _sample(count: int) -> np.ndarray:
        u = rng.uniform(0.0, 2.0 * math.pi, size=count)
        v = rng.uniform(0.0, 2.0 * math.pi, size=count)
        low = np.column_stack(
            [(3.0 + np.cos(v)) * np.cos(u), (3.0 + np.cos(v)) * np.sin(u), np.sin(v)]
        )
        return np.ascontiguousarray(low @ q_mat.T, dtype=np.float64)

    return _sample(n), _sample(m)


def _geo_pair(rng: np.random.Generator, n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    def _sample(count: int) -> np.ndarray:
        lat = np.arcsin(rng.uniform(-1.0, 1.0, size=count))
        lon = rng.uniform(-math.pi, math.pi, size=count)
        return np.ascontiguousarray(np.column_stack((lat, lon)), dtype=np.float64)

    return _sample(n), _sample(m)


def _boxes_from_points(
    rng: np.random.Generator,
    pts: np.ndarray,
    count: int,
    half_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    idx = rng.integers(0, pts.shape[0], size=count)
    centers = pts[idx]
    low = np.ascontiguousarray(centers - half_width, dtype=np.float64)
    high = np.ascontiguousarray(centers + half_width, dtype=np.float64)
    return low, high


def _square_dist_matrix(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    mat = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    np.fill_diagonal(mat, 0.0)
    return np.ascontiguousarray(mat, dtype=np.float64)


def _build_datasets() -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    pts_2d_20k, qs_2d_1k = _clustered_pair(rng, 20_000, 1_000, 2)
    pts_3d_20k, qs_3d_1k = _clustered_pair(rng, 20_000, 1_000, 3)
    pts_3d_10k, qs_3d_512 = _clustered_pair(rng, 10_000, 512, 3)
    pts_3d_5k = pts_3d_10k[:5_000].copy()
    pts_3d_3k = pts_3d_10k[:3_000].copy()
    pts_2d_8k = pts_2d_20k[:8_000].copy()
    pts_2d_5k = pts_2d_20k[:5_000].copy()
    pts_2d_3k = pts_2d_20k[:3_000].copy()
    pts_2d_2k = pts_2d_20k[:2_000].copy()
    pts_8d_3k = _clustered(rng, 3_000, 8)
    pts_16d_10k, qs_16d_512 = _clustered_pair(rng, 10_000, 512, 16, centers=16)
    cos_32d_5k = np.ascontiguousarray(rng.normal(size=(5_000, 32)), dtype=np.float64)
    cos_q_32d_256 = np.ascontiguousarray(rng.normal(size=(256, 32)), dtype=np.float64)
    torus_4k_32d, torus_q_256_32d = _torus_pair(rng, 4_000, 256, 32)
    geo_5k, geo_q_256 = _geo_pair(rng, 5_000, 256)
    dyn_3d_256 = _clustered(rng, 256, 3)
    box_lo_3d, box_hi_3d = _boxes_from_points(rng, pts_3d_20k, 200, 0.8)
    box_lo_2d, box_hi_2d = _boxes_from_points(rng, pts_2d_20k, 200, 0.8)
    dist_sq_1k = _square_dist_matrix(pts_3d_3k[:1_000])

    # Ordered / interval / SFC datasets.
    vals_50k = np.ascontiguousarray(rng.uniform(-10.0, 10.0, size=50_000), dtype=np.float64)
    seg_starts = rng.integers(0, 49_900, size=2_000)
    seg_ends = np.minimum(50_000, seg_starts + rng.integers(5, 10_000, size=2_000))
    seg_ranges = np.ascontiguousarray(np.column_stack((seg_starts, seg_ends)), dtype=np.int64)
    lazy_starts = rng.integers(0, 49_000, size=400)
    lazy_ends = np.minimum(50_000, lazy_starts + rng.integers(10, 5_000, size=400))
    lazy_deltas = rng.uniform(-2.0, 2.0, size=400)

    iv_lo = rng.uniform(0.0, 100.0, size=20_000)
    iv_hi = iv_lo + rng.uniform(0.1, 2.0, size=20_000)
    ivs_20k = np.ascontiguousarray(np.column_stack((iv_lo, iv_hi)), dtype=np.float64)
    pts_1d_20k = np.ascontiguousarray(rng.uniform(0.0, 102.0, size=20_000), dtype=np.float64)
    probes_1k = np.ascontiguousarray(rng.uniform(0.0, 102.0, size=1_000), dtype=np.float64)
    ov_lo = rng.uniform(0.0, 98.0, size=200)
    ov_hi = ov_lo + rng.uniform(0.2, 2.5, size=200)

    rx0 = rng.uniform(0.0, 100.0, size=10_000)
    ry0 = rng.uniform(0.0, 100.0, size=10_000)
    rx1 = rx0 + rng.uniform(0.2, 3.0, size=10_000)
    ry1 = ry0 + rng.uniform(0.2, 3.0, size=10_000)
    rects_10k = np.ascontiguousarray(np.column_stack((rx0, ry0, rx1, ry1)), dtype=np.float64)

    keys_50k = np.ascontiguousarray(rng.uniform(0.0, 100.0, size=50_000), dtype=np.float64)
    bt_lo = np.ascontiguousarray(rng.uniform(0.0, 95.0, size=2_000), dtype=np.float64)
    bt_hi = np.ascontiguousarray(bt_lo + rng.uniform(0.2, 2.0, size=2_000), dtype=np.float64)
    bt_probes = np.ascontiguousarray(rng.uniform(0.0, 100.0, size=2_000), dtype=np.float64)
    bt_ranks = rng.integers(0, 50_000, size=2_000)
    bt_dyn_keys = np.ascontiguousarray(rng.uniform(200.0, 300.0, size=2_000), dtype=np.float64)

    sbt_pts_20k = np.ascontiguousarray(rng.uniform(0.0, 100.0, size=(20_000, 2)), dtype=np.float64)
    sbt_lo = np.ascontiguousarray(rng.uniform(0.0, 88.0, size=(500, 2)), dtype=np.float64)
    sbt_hi = np.ascontiguousarray(sbt_lo + rng.uniform(1.0, 8.0, size=(500, 2)), dtype=np.float64)
    sbt_dyn_pts = np.ascontiguousarray(rng.uniform(0.0, 100.0, size=(1_000, 2)), dtype=np.float64)

    sfc_xy = np.ascontiguousarray(rng.integers(0, 65_535, size=(100_000, 2)), dtype=np.uint32)
    sfc_xyz = np.ascontiguousarray(rng.integers(0, 1_024, size=(100_000, 3)), dtype=np.uint32)

    return {
        "pts_2d_20k": pts_2d_20k,
        "qs_2d_1k": qs_2d_1k,
        "pts_3d_20k": pts_3d_20k,
        "qs_3d_1k": qs_3d_1k,
        "pts_3d_10k": pts_3d_10k,
        "qs_3d_512": qs_3d_512,
        "pts_3d_5k": pts_3d_5k,
        "pts_3d_3k": pts_3d_3k,
        "pts_2d_8k": pts_2d_8k,
        "pts_2d_5k": pts_2d_5k,
        "pts_2d_3k": pts_2d_3k,
        "pts_2d_2k": pts_2d_2k,
        "pts_8d_3k": pts_8d_3k,
        "pts_16d_10k": pts_16d_10k,
        "qs_16d_512": qs_16d_512,
        "cos_32d_5k": cos_32d_5k,
        "cos_q_32d_256": cos_q_32d_256,
        "torus_4k_32d": torus_4k_32d,
        "torus_q_256_32d": torus_q_256_32d,
        "geo_5k": geo_5k,
        "geo_q_256": geo_q_256,
        "dyn_3d_256": dyn_3d_256,
        "box_lo_3d": box_lo_3d,
        "box_hi_3d": box_hi_3d,
        "box_lo_2d": box_lo_2d,
        "box_hi_2d": box_hi_2d,
        "dist_sq_1k": dist_sq_1k,
        "vals_50k": vals_50k,
        "seg_ranges": seg_ranges,
        "lazy_starts": lazy_starts,
        "lazy_ends": lazy_ends,
        "lazy_deltas": lazy_deltas,
        "ivs_20k": ivs_20k,
        "pts_1d_20k": pts_1d_20k,
        "probes_1k": probes_1k,
        "ov_lo": ov_lo,
        "ov_hi": ov_hi,
        "rects_10k": rects_10k,
        "keys_50k": keys_50k,
        "bt_lo": bt_lo,
        "bt_hi": bt_hi,
        "bt_probes": bt_probes,
        "bt_ranks": bt_ranks,
        "bt_dyn_keys": bt_dyn_keys,
        "sbt_pts_20k": sbt_pts_20k,
        "sbt_lo": sbt_lo,
        "sbt_hi": sbt_hi,
        "sbt_dyn_pts": sbt_dyn_pts,
        "sfc_xy": sfc_xy,
        "sfc_xyz": sfc_xyz,
    }


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _check_knn(res: Any, m: int, k: int) -> None:
    _expect(
        res.indices.shape == (m, k) and res.distances.shape == (m, k),
        f"unexpected kNN shape {res.indices.shape}, expected {(m, k)}",
    )


def _check_radius(res: Any, m: int) -> None:
    _expect(res.indptr.shape == (m + 1,), f"unexpected radius indptr shape {res.indptr.shape}")


def _check_mst(res: Any, n: int) -> None:
    _expect(
        res.edges.shape == (n - 1, 2) and math.isfinite(res.total_weight),
        f"invalid MST result for n={n}: shape={res.edges.shape}",
    )


def _build_cases(d: dict[str, Any]) -> list[CaseSpec]:
    def _cover_dyn(t: CoverTree) -> int:
        ids = t.insert(d["dyn_3d_256"])
        t.remove(ids)
        return len(t)

    def _seg_lazy(s: SegmentTree) -> np.ndarray:
        for a, b, delta in zip(d["lazy_starts"], d["lazy_ends"], d["lazy_deltas"], strict=True):
            s.range_add(int(a), int(b), float(delta))
        res = s.query(d["seg_ranges"][:400])
        assert isinstance(res, np.ndarray)
        return res

    def _seg_iv_query(s: SegmentTree) -> tuple[int, float, float]:
        indptr, indices = s.stab(d["probes_1k"])
        meas = s.measure()
        depth, _ = s.max_depth()
        return int(indices.size), float(meas), float(depth)

    def _iv_tree_query(it: IntervalTree) -> tuple[int, int]:
        _, hits = it.stab(d["probes_1k"])
        ov_total = sum(
            int(it.query_overlap(float(a), float(b)).size)
            for a, b in zip(d["ov_lo"], d["ov_hi"], strict=True)
        )
        return int(hits.size), ov_total

    def _bt_order_stats(bt: BTree) -> int:
        acc = 0
        for x, r in zip(d["bt_probes"], d["bt_ranks"], strict=True):
            acc += bt.rank(float(x))
            _, val = bt.select(int(r))
            acc += val
        return acc

    def _bt_dynamic(bt: BTree) -> int:
        bt.insert(d["bt_dyn_keys"])
        bt.remove(d["bt_dyn_keys"])
        return len(bt)

    def _sbt_dynamic(sbt: SpatialBTree) -> int:
        ids = sbt.insert(d["sbt_dyn_pts"])
        sbt.remove(ids)
        return len(sbt)

    def _sfc_roundtrip(_: Any) -> int:
        m2 = morton_encode(d["sfc_xy"])
        d2 = morton_decode(m2, dim=2)
        m3 = morton_encode(d["sfc_xyz"])
        d3 = morton_decode(m3, dim=3)
        h2 = hilbert_encode(d["sfc_xy"], bits=16)
        dh2 = hilbert_decode(h2, bits=16)
        return int(d2.shape[0] + d3.shape[0] + dh2.shape[0])

    return [
        # --- 1. Proximity (single-tree build + query) ---
        CaseSpec(
            name="kdtree_knn_3d",
            suite="proximity",
            workload="n=20k d=3 q=1000 k=10",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: KdTree(d["pts_3d_20k"], leaf_size=16),
            query_fn=lambda t: t.query_knn(d["qs_3d_1k"], k=10),
            check_fn=lambda r: _check_knn(r, 1_000, 10),
        ),
        CaseSpec(
            name="kdtree_veb_knn_3d",
            suite="proximity",
            workload="n=20k d=3 q=1000 k=10 veb",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: KdTree(d["pts_3d_20k"], leaf_size=16, layout="veb"),
            query_fn=lambda t: t.query_knn(d["qs_3d_1k"], k=10),
            check_fn=lambda r: _check_knn(r, 1_000, 10),
        ),
        CaseSpec(
            name="kdtree_borrow_knn_3d",
            suite="proximity",
            workload="n=20k d=3 q=1000 k=10 borrow",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: (
                d["pts_3d_20k"].setflags(write=False),
                KdTree(d["pts_3d_20k"], leaf_size=16, copy_data=False),
            )[1],
            query_fn=lambda t: t.query_knn(d["qs_3d_1k"], k=10),
            check_fn=lambda r: _check_knn(r, 1_000, 10),
        ),
        CaseSpec(
            name="kdtree_knn_16d",
            suite="proximity",
            workload="n=10k d=16 q=512 k=10",
            n_points=10_000,
            n_queries=512,
            build_fn=lambda: KdTree(d["pts_16d_10k"], leaf_size=16),
            query_fn=lambda t: t.query_knn(d["qs_16d_512"], k=10),
            check_fn=lambda r: _check_knn(r, 512, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="kdtree_radius_3d",
            suite="proximity",
            workload="n=20k d=3 q=1000 r=0.8",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: KdTree(d["pts_3d_20k"], leaf_size=16),
            query_fn=lambda t: t.query_radius(d["qs_3d_1k"], radius=0.8),
            check_fn=lambda r: _check_radius(r, 1_000),
        ),
        CaseSpec(
            name="kdtree_count_radius_3d",
            suite="proximity",
            workload="n=20k d=3 q=1000 r=0.8 cnt",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: KdTree(d["pts_3d_20k"], leaf_size=16),
            query_fn=lambda t: t.count_radius(d["qs_3d_1k"], radius=0.8),
            check_fn=lambda r: _expect(r.shape == (1_000,), f"bad count shape {r.shape}"),
        ),
        CaseSpec(
            name="kdtree_box_3d",
            suite="proximity",
            workload="n=20k d=3 q=200 boxes",
            n_points=20_000,
            n_queries=200,
            build_fn=lambda: KdTree(d["pts_3d_20k"], leaf_size=16),
            query_fn=lambda t: [
                t.query_box(lo, hi) for lo, hi in zip(d["box_lo_3d"], d["box_hi_3d"], strict=True)
            ],
            check_fn=lambda r: _expect(len(r) == 200, f"bad box count {len(r)}"),
        ),
        CaseSpec(
            name="quadtree_knn_2d",
            suite="proximity",
            workload="n=20k d=2 q=1000 k=10",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: QuadTree(d["pts_2d_20k"], leaf_size=16),
            query_fn=lambda t: t.query_knn(d["qs_2d_1k"], k=10),
            check_fn=lambda r: _check_knn(r, 1_000, 10),
        ),
        CaseSpec(
            name="quadtree_radius_2d",
            suite="proximity",
            workload="n=20k d=2 q=1000 r=0.8",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: QuadTree(d["pts_2d_20k"], leaf_size=16),
            query_fn=lambda t: t.query_radius(d["qs_2d_1k"], radius=0.8),
            check_fn=lambda r: _check_radius(r, 1_000),
        ),
        CaseSpec(
            name="quadtree_box_2d",
            suite="proximity",
            workload="n=20k d=2 q=200 boxes",
            n_points=20_000,
            n_queries=200,
            build_fn=lambda: QuadTree(d["pts_2d_20k"], leaf_size=16),
            query_fn=lambda t: [
                t.query_box(lo, hi) for lo, hi in zip(d["box_lo_2d"], d["box_hi_2d"], strict=True)
            ],
            check_fn=lambda r: _expect(len(r) == 200, f"bad box count {len(r)}"),
        ),
        CaseSpec(
            name="splittree_knn_3d",
            suite="proximity",
            workload="n=20k d=3 q=1000 k=10 veb",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: SplitTree(d["pts_3d_20k"], layout="veb"),
            query_fn=lambda t: t.query_knn(d["qs_3d_1k"], k=10),
            check_fn=lambda r: _check_knn(r, 1_000, 10),
        ),
        CaseSpec(
            name="covertree_knn_3d",
            suite="proximity",
            workload="n=10k d=3 q=512 k=10",
            n_points=10_000,
            n_queries=512,
            build_fn=lambda: CoverTree(d["pts_3d_10k"], base=1.3),
            query_fn=lambda t: t.query_knn(d["qs_3d_512"], k=10),
            check_fn=lambda r: _check_knn(r, 512, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="covertree_haversine",
            suite="proximity",
            workload="n=5k S2 q=256 k=10",
            n_points=5_000,
            n_queries=256,
            build_fn=lambda: CoverTree(d["geo_5k"], metric="haversine", base=1.3),
            query_fn=lambda t: t.query_knn(d["geo_q_256"], k=10),
            check_fn=lambda r: _check_knn(r, 256, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="covertree_precomputed",
            suite="proximity",
            workload="n=1k sq mat all-10NN",
            n_points=1_000,
            n_queries=1_000,
            build_fn=lambda: CoverTree.from_precomputed(d["dist_sq_1k"], base=1.3),
            query_fn=lambda t: dual_knn(t, k=10, exclude_self=True),
            check_fn=lambda r: _check_knn(r, 1_000, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="covertree_dynamic",
            suite="proximity",
            workload="n=5k d=3 ins+rem=256",
            n_points=5_000,
            n_queries=256,
            build_fn=lambda: CoverTree(d["pts_3d_5k"], base=1.3),
            query_fn=_cover_dyn,
            check_fn=lambda n: _expect(n == 5_000, f"unexpected covertree size {n}"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="greedytree_knn_3d",
            suite="proximity",
            workload="n=10k d=3 q=512 k=10 veb",
            n_points=10_000,
            n_queries=512,
            build_fn=lambda: GreedyTree(d["pts_3d_10k"], layout="veb"),
            query_fn=lambda t: t.query_knn(d["qs_3d_512"], k=10),
            check_fn=lambda r: _check_knn(r, 512, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="greedytree_torus_32d",
            suite="proximity",
            workload="n=4k T2->R32 q=256 k=10",
            n_points=4_000,
            n_queries=256,
            build_fn=lambda: GreedyTree(d["torus_4k_32d"], layout="veb"),
            query_fn=lambda t: t.query_knn(d["torus_q_256_32d"], k=10),
            check_fn=lambda r: _check_knn(r, 256, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="greedy_permutation_3d",
            suite="proximity",
            workload="n=10k d=3 exact perm",
            n_points=10_000,
            n_queries=0,
            build_fn=None,
            query_fn=lambda _: greedy_permutation(d["pts_3d_10k"]),
            check_fn=lambda r: _expect(r.order.shape == (10_000,), "bad greedy perm shape"),
            query_reps=5,
        ),
        # --- 2. Approximate Nearest Neighbors ---
        CaseSpec(
            name="nndescent_16d",
            suite="ann",
            workload="n=10k d=16 q=512 k=10",
            n_points=10_000,
            n_queries=512,
            build_fn=lambda: NNDescent(d["pts_16d_10k"], n_neighbors=15, seed=42),
            query_fn=lambda t: t.query_knn(d["qs_16d_512"], k=10, epsilon=0.1),
            check_fn=lambda r: _check_knn(r, 512, 10),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="nndescent_cosine_32d",
            suite="ann",
            workload="n=5k d=32 cos q=256 k=10",
            n_points=5_000,
            n_queries=256,
            build_fn=lambda: NNDescent(d["cos_32d_5k"], n_neighbors=15, metric="cosine", seed=42),
            query_fn=lambda t: t.query_knn(d["cos_q_32d_256"], k=10, epsilon=0.1),
            check_fn=lambda r: _check_knn(r, 256, 10),
            build_reps=3,
            query_reps=5,
        ),
        # --- 3. Generic Dual-Tree Traversals ---
        CaseSpec(
            name="dual_knn_kdtree_3d",
            suite="dual_tree",
            workload="n=5k d=3 all-10NN",
            n_points=5_000,
            n_queries=5_000,
            build_fn=lambda: KdTree(d["pts_3d_5k"], leaf_size=16),
            query_fn=lambda t: dual_knn(t, k=10, exclude_self=True),
            check_fn=lambda r: _check_knn(r, 5_000, 10),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="dual_radius_kdtree_3d",
            suite="dual_tree",
            workload="n=5k d=3 r=0.6 graph",
            n_points=5_000,
            n_queries=5_000,
            build_fn=lambda: KdTree(d["pts_3d_5k"], leaf_size=16),
            query_fn=lambda t: dual_radius_graph(t, radius=0.6, exclude_self=True),
            check_fn=lambda r: _check_radius(r, 5_000),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="dual_knn_quadtree_2d",
            suite="dual_tree",
            workload="n=5k d=2 all-10NN",
            n_points=5_000,
            n_queries=5_000,
            build_fn=lambda: QuadTree(d["pts_2d_5k"], leaf_size=16),
            query_fn=lambda t: dual_knn(t, k=10, exclude_self=True),
            check_fn=lambda r: _check_knn(r, 5_000, 10),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="dual_knn_splittree_3d",
            suite="dual_tree",
            workload="n=5k d=3 all-10NN",
            n_points=5_000,
            n_queries=5_000,
            build_fn=lambda: SplitTree(d["pts_3d_5k"]),
            query_fn=lambda t: dual_knn(t, k=10, exclude_self=True),
            check_fn=lambda r: _check_knn(r, 5_000, 10),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="dual_knn_covertree_3d",
            suite="dual_tree",
            workload="n=3k d=3 all-10NN",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: CoverTree(d["pts_3d_3k"], base=1.3),
            query_fn=lambda t: dual_knn(t, k=10, exclude_self=True),
            check_fn=lambda r: _check_knn(r, 3_000, 10),
            build_reps=2,
            query_reps=3,
        ),
        CaseSpec(
            name="dual_knn_greedytree_3d",
            suite="dual_tree",
            workload="n=3k d=3 all-10NN",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: GreedyTree(d["pts_3d_3k"]),
            query_fn=lambda t: dual_knn(t, k=10, exclude_self=True),
            check_fn=lambda r: _check_knn(r, 3_000, 10),
            build_reps=2,
            query_reps=3,
        ),
        # --- 4. Minimum Spanning Trees ---
        CaseSpec(
            name="mst_kdtree_2d",
            suite="mst",
            workload="n=8k d=2 DTB-KdTree",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: KdTree(d["pts_2d_8k"], leaf_size=16),
            query_fn=lambda t: mst(t),
            check_fn=lambda r: _check_mst(r, 8_000),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="mst_kdtree_8d",
            suite="mst",
            workload="n=3k d=8 DTB-KdTree",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: KdTree(d["pts_8d_3k"], leaf_size=16),
            query_fn=lambda t: mst(t),
            check_fn=lambda r: _check_mst(r, 3_000),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="mst_quadtree_2d",
            suite="mst",
            workload="n=8k d=2 DTB-QuadTree",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=16),
            query_fn=lambda t: mst(t),
            check_fn=lambda r: _check_mst(r, 8_000),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="mst_splittree_3d",
            suite="mst",
            workload="n=3k d=3 DTB-SplitTree",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: SplitTree(d["pts_3d_3k"]),
            query_fn=lambda t: mst(t),
            check_fn=lambda r: _check_mst(r, 3_000),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="mst_covertree_3d",
            suite="mst",
            workload="n=3k d=3 DTB-CoverTree",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: CoverTree(d["pts_3d_3k"], base=1.3),
            query_fn=lambda t: mst(t),
            check_fn=lambda r: _check_mst(r, 3_000),
            build_reps=2,
            query_reps=3,
        ),
        CaseSpec(
            name="mst_greedytree_3d",
            suite="mst",
            workload="n=3k d=3 DTB-GreedyTree",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: GreedyTree(d["pts_3d_3k"]),
            query_fn=lambda t: mst(t),
            check_fn=lambda r: _check_mst(r, 3_000),
            build_reps=2,
            query_reps=3,
        ),
        CaseSpec(
            name="mst_mreach_2d",
            suite="mst",
            workload="n=5k d=2 mreach k=5",
            n_points=5_000,
            n_queries=5_000,
            build_fn=lambda: KdTree(d["pts_2d_5k"], leaf_size=16),
            query_fn=lambda t: mst(t, metric=MutualReachability(k=5)),
            check_fn=lambda r: _check_mst(r, 5_000),
            build_reps=3,
            query_reps=3,
        ),
        CaseSpec(
            name="prim_mst_coords_3d",
            suite="mst",
            workload="n=3k d=3 Prim O(n^2)",
            n_points=3_000,
            n_queries=0,
            build_fn=None,
            query_fn=lambda _: prim_mst(d["pts_3d_3k"]),
            check_fn=lambda r: _check_mst(r, 3_000),
            query_reps=3,
        ),
        CaseSpec(
            name="prim_mst_precomputed",
            suite="mst",
            workload="n=1k square matrix",
            n_points=1_000,
            n_queries=0,
            build_fn=None,
            query_fn=lambda _: prim_mst(d["dist_sq_1k"], precomputed=True),
            check_fn=lambda r: _check_mst(r, 1_000),
            query_reps=3,
        ),
        # --- 5. WSPD & Derived Geometric Algorithms ---
        CaseSpec(
            name="wspd_closest_2d",
            suite="wspd",
            workload="n=3k d=2 s=2.5 32-pairs",
            n_points=3_000,
            n_queries=32,
            build_fn=lambda: Wspd(d["pts_2d_3k"], s=2.5, tree="splittree"),
            query_fn=lambda w: (w.closest_pair(), w.k_closest_pairs(32)),
            check_fn=lambda r: _expect(
                r[0] is not None and r[1].pairs.shape == (32, 2), "bad wspd closest pairs"
            ),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="wspd_spanner_2d",
            suite="wspd",
            workload="n=2k d=2 2-spanner s=12",
            n_points=2_000,
            n_queries=2_000,
            build_fn=lambda: Wspd(d["pts_2d_2k"], s=12.0, tree="splittree"),
            query_fn=lambda w: w.spanner(),
            check_fn=lambda r: _expect(r.edges.shape[0] >= 1_999, "bad spanner edge count"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="wspd_diameter_3d",
            suite="wspd",
            workload="n=3k d=3 eps=0.1 s=40",
            n_points=3_000,
            n_queries=1,
            build_fn=lambda: Wspd(d["pts_3d_3k"], s=40.0, tree="splittree"),
            query_fn=lambda w: w.diameter(),
            check_fn=lambda r: _expect(r.distance > 0.0, "non-positive diameter"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="wspd_ann_2d",
            suite="wspd",
            workload="n=3k d=2 s=2.5 exact 1NN",
            n_points=3_000,
            n_queries=3_000,
            build_fn=lambda: Wspd(d["pts_2d_3k"], s=2.5, tree="splittree"),
            query_fn=lambda w: w.all_nearest_neighbors(approx=False),
            check_fn=lambda r: _check_knn(r, 3_000, 1),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="wspd_approx_mst_2d",
            suite="wspd",
            workload="n=2k d=2 eps=0.2 s=20",
            n_points=2_000,
            n_queries=2_000,
            build_fn=lambda: Wspd(d["pts_2d_2k"], s=20.0, tree="splittree"),
            query_fn=lambda w: w.mst(method="approx"),
            check_fn=lambda r: _check_mst(r, 2_000),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="wspd_bcp_mst_2d",
            suite="wspd",
            workload="n=2k d=2 exact BCP MST",
            n_points=2_000,
            n_queries=2_000,
            build_fn=lambda: Wspd(d["pts_2d_2k"], s=2.5, tree="splittree"),
            query_fn=lambda w: w.mst(method="bcp"),
            check_fn=lambda r: _check_mst(r, 2_000),
            build_reps=3,
            query_reps=5,
        ),
        # --- 6. Planar Kernel Sums (Barnes-Hut & Dual-Tree FMM) ---
        CaseSpec(
            name="barnes_hut_o0_vec",
            suite="kernels",
            workload="n=8k InvSq o=0 th=0.5",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=8),
            query_fn=lambda t: t.barnes_hut(kernel=InverseSquare(1e-2), order=0, theta=0.5),
            check_fn=lambda r: _expect(r.values.shape == (8_000, 2), "bad bh vec shape"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="barnes_hut_o2_vec",
            suite="kernels",
            workload="n=8k InvSq o=2 th=0.5",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=8),
            query_fn=lambda t: t.barnes_hut(kernel=InverseSquare(1e-2), order=2, theta=0.5),
            check_fn=lambda r: _expect(r.values.shape == (8_000, 2), "bad bh vec shape"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="barnes_hut_o2_scalar",
            suite="kernels",
            workload="n=8k Gauss o=2 th=0.5",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=8),
            query_fn=lambda t: t.barnes_hut(kernel=Gaussian(1.5), order=2, theta=0.5),
            check_fn=lambda r: _expect(r.values.shape == (8_000,), "bad bh scalar shape"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="dual_fmm_o0_vec",
            suite="kernels",
            workload="n=8k InvSq o=0 th=0.5",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=8),
            query_fn=lambda t: dual_kernel_sum(t, kernel=InverseSquare(1e-2), order=0, theta=0.5),
            check_fn=lambda r: _expect(r.values.shape == (8_000, 2), "bad fmm vec shape"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="dual_fmm_o1_vec",
            suite="kernels",
            workload="n=8k InvSq o=1 th=0.5",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=8),
            query_fn=lambda t: dual_kernel_sum(t, kernel=InverseSquare(1e-2), order=1, theta=0.5),
            check_fn=lambda r: _expect(r.values.shape == (8_000, 2), "bad fmm vec shape"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="dual_fmm_o1_scalar",
            suite="kernels",
            workload="n=8k Gauss o=1 th=0.5",
            n_points=8_000,
            n_queries=8_000,
            build_fn=lambda: QuadTree(d["pts_2d_8k"], leaf_size=8),
            query_fn=lambda t: dual_kernel_sum(t, kernel=Gaussian(1.5), order=1, theta=0.5),
            check_fn=lambda r: _expect(r.values.shape == (8_000,), "bad fmm scalar shape"),
            build_reps=3,
            query_reps=5,
        ),
        # --- 7. Ordered 1D, Interval, & Space-Filling-Curve Spatial Structures ---
        CaseSpec(
            name="segtree_range_query",
            suite="ordered",
            workload="n=50k sum q=2000 ranges",
            n_points=50_000,
            n_queries=2_000,
            build_fn=lambda: SegmentTree(d["vals_50k"], op="sum"),
            query_fn=lambda s: s.query(d["seg_ranges"]),
            check_fn=lambda r: _expect(r.shape == (2_000,), "bad segtree query shape"),
        ),
        CaseSpec(
            name="segtree_lazy_updates",
            suite="ordered",
            workload="n=50k 400 add + 400 q",
            n_points=50_000,
            n_queries=800,
            build_fn=lambda: SegmentTree(d["vals_50k"], op="sum"),
            query_fn=_seg_lazy,
            check_fn=lambda r: _expect(r.shape == (400,), "bad segtree lazy shape"),
        ),
        CaseSpec(
            name="segtree_intervals_stab",
            suite="ordered",
            workload="n=20k ivs q=1k stab+meas",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: SegmentTree.from_intervals(d["ivs_20k"]),
            query_fn=_seg_iv_query,
            check_fn=lambda r: _expect(r[1] > 0.0 and r[2] >= 1.0, "bad segtree interval metrics"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="rect_union_2d",
            suite="ordered",
            workload="n=10k rects area+perim",
            n_points=10_000,
            n_queries=0,
            build_fn=None,
            query_fn=lambda _: (union_area_2d(d["rects_10k"]), union_perimeter_2d(d["rects_10k"])),
            check_fn=lambda r: _expect(r[0] > 0.0 and r[1] > 0.0, "bad rect union output"),
            query_reps=5,
        ),
        CaseSpec(
            name="interval_tree_stab",
            suite="ordered",
            workload="n=20k ivs q=1k stab+200 ov",
            n_points=20_000,
            n_queries=1_200,
            build_fn=lambda: IntervalTree(d["ivs_20k"], points=d["pts_1d_20k"]),
            query_fn=_iv_tree_query,
            check_fn=lambda r: _expect(r[0] > 0 and r[1] > 0, "empty interval tree hits"),
            build_reps=3,
            query_reps=5,
        ),
        CaseSpec(
            name="btree_range_scan",
            suite="ordered",
            workload="n=50k B=32 q=2000 scans",
            n_points=50_000,
            n_queries=2_000,
            build_fn=lambda: BTree(d["keys_50k"], order=32),
            query_fn=lambda bt: bt.range_scan(d["bt_lo"], d["bt_hi"]),
            check_fn=lambda r: _expect(r[0].shape == (2_001,), "bad btree range scan shape"),
        ),
        CaseSpec(
            name="btree_order_stats",
            suite="ordered",
            workload="n=50k B=32 q=4k rank/sel",
            n_points=50_000,
            n_queries=4_000,
            build_fn=lambda: BTree(d["keys_50k"], order=32),
            query_fn=_bt_order_stats,
            check_fn=lambda r: _expect(r > 0, "bad btree order stats"),
        ),
        CaseSpec(
            name="btree_dynamic",
            suite="ordered",
            workload="n=50k B=32 ins+rem=2000",
            n_points=50_000,
            n_queries=2_000,
            build_fn=lambda: BTree(d["keys_50k"], order=32),
            query_fn=_bt_dynamic,
            check_fn=lambda n: _expect(n == 50_000, f"bad btree size {n}"),
        ),
        CaseSpec(
            name="spatial_btree_box",
            suite="ordered",
            workload="n=20k d=2 B=32 q=500 box",
            n_points=20_000,
            n_queries=500,
            build_fn=lambda: SpatialBTree(
                d["sbt_pts_20k"], bounds=(0.0, 0.0, 100.0, 100.0), order=32
            ),
            query_fn=lambda sbt: sbt.query_box(d["sbt_lo"], d["sbt_hi"]),
            check_fn=lambda r: _expect(r[0].shape == (501,), "bad spatial btree box shape"),
        ),
        CaseSpec(
            name="spatial_btree_dynamic",
            suite="ordered",
            workload="n=20k d=2 ins+rem=1000",
            n_points=20_000,
            n_queries=1_000,
            build_fn=lambda: SpatialBTree(
                d["sbt_pts_20k"], bounds=(0.0, 0.0, 100.0, 100.0), order=32
            ),
            query_fn=_sbt_dynamic,
            check_fn=lambda n: _expect(n == 20_000, f"bad spatial btree size {n}"),
        ),
        CaseSpec(
            name="sfc_morton_hilbert",
            suite="ordered",
            workload="n=100k 2D+3D enc/dec",
            n_points=100_000,
            n_queries=0,
            build_fn=None,
            query_fn=_sfc_roundtrip,
            check_fn=lambda r: _expect(r == 300_000, f"bad sfc count {r}"),
            query_reps=5,
        ),
    ]


def _run_case(spec: CaseSpec, *, use_memray: bool, tmpdir: Path) -> dict[str, Any]:
    if spec.build_fn is not None:
        # 1. Warmup outside tracker to exclude one-time runtime/dispatcher setup.
        warm_idx = spec.build_fn()
        warm_out = spec.query_fn(warm_idx)
        spec.check_fn(warm_out)
        del warm_out, warm_idx
        gc.collect()

        # 2. Memory profiling: build peak/retained + query peak.
        idx, b_mem = _track_memory(
            spec.build_fn, use_memray=use_memray, tmpdir=tmpdir, tag=f"{spec.name}_b"
        )
        out, q_mem = _track_memory(
            lambda: spec.query_fn(idx),
            use_memray=use_memray,
            tmpdir=tmpdir,
            tag=f"{spec.name}_q",
        )
        spec.check_fn(out)
        del out, idx
        gc.collect()

        # 3. Uninstrumented wall-clock timings.
        build_ms, build_iqr_ms, timed_idx = _median_iqr_ms(
            spec.build_fn, reps=spec.build_reps, warmup=0
        )
        query_ms, query_iqr_ms, timed_out = _median_iqr_ms(
            lambda: spec.query_fn(timed_idx), reps=spec.query_reps, warmup=1
        )
        spec.check_fn(timed_out)
        del timed_out, timed_idx
        gc.collect()

        overall_peak = max(b_mem.peak_bytes, b_mem.retained_bytes + q_mem.peak_bytes)
        total_ms = round(build_ms + query_ms, 4)
        query_us = round((query_ms * 1000.0) / spec.n_queries, 3) if spec.n_queries > 0 else None
        return {
            "name": spec.name,
            "suite": spec.suite,
            "workload": spec.workload,
            "kind": "index_query",
            "n_points": spec.n_points,
            "n_queries": spec.n_queries,
            "build_ms": build_ms,
            "build_iqr_ms": build_iqr_ms,
            "query_ms": query_ms,
            "query_iqr_ms": query_iqr_ms,
            "query_us": query_us,
            "total_ms": total_ms,
            "build_peak_kb": round(b_mem.peak_bytes / 1024.0, 2),
            "retained_kb": round(b_mem.retained_bytes / 1024.0, 2),
            "query_peak_kb": round(q_mem.peak_bytes / 1024.0, 2),
            "overall_peak_kb": round(overall_peak / 1024.0, 2),
            "bytes_per_point": round(overall_peak / float(spec.n_points), 1),
            "build_allocs": b_mem.allocs,
            "query_allocs": q_mem.allocs,
        }

    # One-shot algorithm (no separate reusable index).
    warm_out = spec.query_fn(None)
    spec.check_fn(warm_out)
    del warm_out
    gc.collect()

    out, mem = _track_memory(
        lambda: spec.query_fn(None),
        use_memray=use_memray,
        tmpdir=tmpdir,
        tag=f"{spec.name}_one",
    )
    spec.check_fn(out)
    del out
    gc.collect()

    total_ms, total_iqr_ms, timed_out = _median_iqr_ms(
        lambda: spec.query_fn(None), reps=spec.query_reps, warmup=0
    )
    spec.check_fn(timed_out)
    del timed_out
    gc.collect()

    return {
        "name": spec.name,
        "suite": spec.suite,
        "workload": spec.workload,
        "kind": "one_shot",
        "n_points": spec.n_points,
        "n_queries": spec.n_queries,
        "build_ms": None,
        "build_iqr_ms": None,
        "query_ms": None,
        "query_iqr_ms": None,
        "query_us": None,
        "total_ms": total_ms,
        "total_iqr_ms": total_iqr_ms,
        "build_peak_kb": round(mem.peak_bytes / 1024.0, 2),
        "retained_kb": round(mem.retained_bytes / 1024.0, 2),
        "query_peak_kb": 0.0,
        "overall_peak_kb": round(mem.peak_bytes / 1024.0, 2),
        "bytes_per_point": round(mem.peak_bytes / float(spec.n_points), 1),
        "build_allocs": mem.allocs,
        "query_allocs": 0,
    }


def _git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def _geomean(values: list[float]) -> float:
    pos = [v for v in values if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _summarize_suites(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_suite.setdefault(row["suite"], []).append(row)

    suites_out: dict[str, Any] = {}
    for suite, items in by_suite.items():
        totals = [float(r["total_ms"]) for r in items]
        queries = [float(r["query_ms"]) for r in items if r["query_ms"] is not None]
        peaks = [float(r["overall_peak_kb"]) for r in items]
        suites_out[suite] = {
            "cases": len(items),
            "sum_total_ms": round(sum(totals), 2),
            "geomean_total_ms": round(_geomean(totals), 3),
            "geomean_query_ms": round(_geomean(queries), 3) if queries else None,
            "max_peak_mb": round(max(peaks) / 1024.0, 2),
            "geomean_peak_mb": round(_geomean(peaks) / 1024.0, 3),
        }

    all_totals = [float(r["total_ms"]) for r in rows]
    all_queries = [float(r["query_ms"]) for r in rows if r["query_ms"] is not None]
    all_peaks = [float(r["overall_peak_kb"]) for r in rows]
    return {
        "suites": suites_out,
        "overall": {
            "cases": len(rows),
            "sum_total_ms": round(sum(all_totals), 2),
            "geomean_total_ms": round(_geomean(all_totals), 3),
            "geomean_query_ms": round(_geomean(all_queries), 3) if all_queries else None,
            "max_peak_mb": round(max(all_peaks) / 1024.0, 2),
            "geomean_peak_mb": round(_geomean(all_peaks) / 1024.0, 3),
        },
    }


def _fmt_opt(val: float | None, width: int = 8, prec: int = 2) -> str:
    if val is None:
        return f"{'—':>{width}s}"
    return f"{val:{width}.{prec}f}"


def _fmt_delta(cur: float | None, prev: float | None, width: int = 8) -> str:
    if cur is None or prev is None or prev <= 0.0:
        return f"{'—':>{width}s}"
    pct = 100.0 * (cur - prev) / prev
    return f"{pct:+{width - 1}.1f}%"


def _print_report(
    meta: dict[str, Any],
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    prev_map: dict[str, dict[str, Any]] | None,
) -> None:
    git = meta["git"]
    dirty = "*" if git.get("dirty") else ""
    print(
        f"spatial-trees {meta['version']} baseline | {meta['machine']} | Py {meta['python']} | "
        f"parallel={meta['spatial_trees_parallel']} | threads={meta['threads']} | "
        f"mem={meta['memory_backend']} | git={git['commit']}{dirty}"
    )

    has_cmp = prev_map is not None
    hdr = (
        f"{'Algorithm':24s} {'Workload':26s} {'Build(ms)':>9s} {'Query(ms)':>9s} {'Total(ms)':>9s} "
        f"{'Peak(MB)':>8s} {'Ret(MB)':>7s} {'QPeak(KB)':>9s} {'B/pt':>7s} {'Allocs(B/Q)':>11s}"
    )
    if has_cmp:
        hdr += f" {'ΔQry(%)':>8s} {'ΔTot(%)':>8s} {'ΔPeak(%)':>8s}"

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_suite.setdefault(row["suite"], []).append(row)

    for suite in SUITES:
        items = by_suite.get(suite)
        if not items:
            continue
        print(f"\n=== {suite} ({len(items)} cases) ===")
        print(hdr)
        print("-" * len(hdr))
        for r in items:
            alloc_str = f"{r['build_allocs']}/{r['query_allocs']}"
            if len(alloc_str) > 11:
                b_a = (
                    f"{r['build_allocs'] / 1000.0:.0f}k"
                    if r["build_allocs"] >= 10_000
                    else str(r["build_allocs"])
                )
                q_a = (
                    f"{r['query_allocs'] / 1000.0:.0f}k"
                    if r["query_allocs"] >= 10_000
                    else str(r["query_allocs"])
                )
                alloc_str = f"{b_a}/{q_a}"
            line = (
                f"{r['name']:24s} {r['workload']:26s} "
                f"{_fmt_opt(r['build_ms'], 9, 2)} {_fmt_opt(r['query_ms'], 9, 2)} "
                f"{r['total_ms']:9.2f} "
                f"{r['overall_peak_kb'] / 1024.0:8.2f} {r['retained_kb'] / 1024.0:7.2f} "
                f"{r['query_peak_kb']:9.1f} {r['bytes_per_point']:7.1f} {alloc_str:>11s}"
            )
            if has_cmp and prev_map is not None:
                prev = prev_map.get(r["name"])
                dq = _fmt_delta(r["query_ms"], prev["query_ms"] if prev else None)
                dt = _fmt_delta(r["total_ms"], prev["total_ms"] if prev else None)
                dp = _fmt_delta(r["overall_peak_kb"], prev["overall_peak_kb"] if prev else None)
                line += f" {dq} {dt} {dp}"
            print(line)

    print("\n=== Suite Summary ===")
    shdr = (
        f"{'Suite':12s} {'Cases(#)':>8s} {'Sum(ms)':>10s} "
        f"{'GM Tot(ms)':>10s} {'GM Qry(ms)':>10s} {'Max(MB)':>8s} {'GM(MB)':>8s}"
    )
    print(shdr)
    print("-" * len(shdr))
    for suite in SUITES:
        s = summary["suites"].get(suite)
        if not s:
            continue
        print(
            f"{suite:12s} {s['cases']:8d} {s['sum_total_ms']:10.2f} "
            f"{s['geomean_total_ms']:10.3f} {_fmt_opt(s['geomean_query_ms'], 10, 3)} "
            f"{s['max_peak_mb']:8.2f} {s['geomean_peak_mb']:8.3f}"
        )
    ov = summary["overall"]
    print("-" * len(shdr))
    print(
        f"{'OVERALL':12s} {ov['cases']:8d} {ov['sum_total_ms']:10.2f} "
        f"{ov['geomean_total_ms']:10.3f} {_fmt_opt(ov['geomean_query_ms'], 10, 3)} "
        f"{ov['max_peak_mb']:8.2f} {ov['geomean_peak_mb']:8.3f}"
    )

    if has_cmp and prev_map is not None:
        matched = [(r, prev_map[r["name"]]) for r in rows if r["name"] in prev_map]
        if matched:
            t_ratios = [r["total_ms"] / p["total_ms"] for r, p in matched if p["total_ms"] > 0]
            q_ratios = [
                r["query_ms"] / p["query_ms"]
                for r, p in matched
                if r["query_ms"] is not None and p["query_ms"] is not None and p["query_ms"] > 0
            ]
            m_ratios = [
                r["overall_peak_kb"] / p["overall_peak_kb"]
                for r, p in matched
                if p["overall_peak_kb"] > 0
            ]
            gm_t = (_geomean(t_ratios) - 1.0) * 100.0 if t_ratios else 0.0
            gm_q = (_geomean(q_ratios) - 1.0) * 100.0 if q_ratios else 0.0
            gm_m = (_geomean(m_ratios) - 1.0) * 100.0 if m_ratios else 0.0
            regressions = [
                r["name"]
                for r, p in matched
                if (p["total_ms"] > 0 and r["total_ms"] / p["total_ms"] > 1.10)
                or (p["overall_peak_kb"] > 0 and r["overall_peak_kb"] / p["overall_peak_kb"] > 1.10)
            ]
            print(
                f"\nDelta vs baseline ({len(matched)} matched): "
                f"geomean query={gm_q:+.1f}%, total={gm_t:+.1f}%, peak_mem={gm_m:+.1f}%"
            )
            if regressions:
                print(f"Regressions (>10%): {', '.join(regressions)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast (<60s) peak-memory, query, and overall performance baseline."
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=("all", *SUITES),
        help="Subset of algorithm suites to run (default: all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Baseline JSON snapshot path.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Overwrite the baseline JSON snapshot even if it already exists.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Explicit baseline JSON path to compare against.",
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="Compare an existing candidate JSON snapshot against --compare without re-running.",
    )
    parser.add_argument(
        "--threads",
        type=str,
        default=_THREAD_MODE,
        help="Rayon thread count ('1' default for determinism, '0'/'all' for all cores).",
    )
    args = parser.parse_args()

    selected = set(args.suite) if args.suite else {"all"}
    if args.from_json is not None:
        cand = json.loads(args.from_json.read_text(encoding="utf-8"))
        rows = [r for r in cand.get("cases", []) if "all" in selected or r["suite"] in selected]
        summary = _summarize_suites(rows)
        meta = cand["metadata"]
        cmp_path = args.compare if args.compare is not None else args.out
        prev_data = json.loads(cmp_path.read_text(encoding="utf-8"))
        prev_map = {r["name"]: r for r in prev_data.get("cases", [])}
        _print_report(meta, rows, summary, prev_map)
        return

    t_wall0 = time.perf_counter()
    use_memray = _has_memray()

    datasets = _build_datasets()
    all_cases = _build_cases(datasets)
    cases = [c for c in all_cases if "all" in selected or c.suite in selected]

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="spatial_trees_baseline_") as tmp:
        tmpdir = Path(tmp)
        for spec in cases:
            rows.append(_run_case(spec, use_memray=use_memray, tmpdir=tmpdir))

    elapsed_s = round(time.perf_counter() - t_wall0, 2)
    summary = _summarize_suites(rows)
    meta = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": __version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "spatial_trees_parallel": bool(has_parallel()),
        "threads": _THREAD_MODE,
        "memory_backend": "memray" if use_memray else "tracemalloc",
        "elapsed_s": elapsed_s,
        "git": _git_info(),
    }

    default_cmp = args.out if args.out.exists() else None
    cmp_path = args.compare if args.compare is not None else default_cmp
    prev_map: dict[str, dict[str, Any]] | None = None
    if cmp_path is not None and cmp_path.exists():
        prev_data = json.loads(cmp_path.read_text(encoding="utf-8"))
        prev_map = {r["name"]: r for r in prev_data.get("cases", [])}

    _print_report(meta, rows, summary, prev_map if not args.save else None)

    should_save = args.save or (not args.out.exists() and "all" in selected)
    if should_save:
        payload = {"metadata": meta, "summary": summary, "cases": rows}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved baseline snapshot to {args.out} (elapsed {elapsed_s:.2f}s)")
    else:
        print(f"\nElapsed: {elapsed_s:.2f}s (run `just baseline-save` to update {args.out})")


if __name__ == "__main__":
    main()
