# `spatial-trees`

*Spatial, metric, and interval trees and algorithms for Python, Rust, and WebAssembly.*

[![CI](https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=)](https://github.com/peekxc/spatial-trees/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/docs.yml?branch=main&style=flat-square&logo=zensical&logoColor=white&label=)](https://peekxc.github.io/spatial-trees/)
[![Version](https://img.shields.io/badge/-v0.1.0-ea580c?style=flat-square&logo=pypi&logoColor=white)](https://github.com/peekxc/spatial-trees/releases)
[![Python](https://img.shields.io/badge/-3.12--3.14-3776ab?style=flat-square&logo=python&logoColor=white)](https://github.com/peekxc/spatial-trees/blob/main/pyproject.toml)
[![Rust](https://img.shields.io/badge/-spatial__trees--core-dea584?style=flat-square&logo=rust&logoColor=black)](https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core)
[![WASM](https://img.shields.io/badge/-198.1%20KB%20gzip-654ff0?style=flat-square&logo=webassembly&logoColor=white)](https://peekxc.github.io/spatial-trees/playground/)
[![License](https://img.shields.io/badge/-Apache--2.0-16a34a?style=flat-square&logo=apache&logoColor=white)](https://github.com/peekxc/spatial-trees/blob/main/LICENSE)

`spatial-trees` provides exact and approximate spatial, metric, and interval trees for common problems in computational geometry—proximity search, metric minimum spanning trees, hierarchical kernel sums, and range or interval queries. A single pure-Rust core compiles to a ~1.7 MB Python extension whose only runtime dependency is NumPy, and to a < 200 KB gzipped WebAssembly module you can try live in the **[interactive Playground](https://peekxc.github.io/spatial-trees/playground/)**.

The goal is [competitive CPU performance](https://peekxc.github.io/spatial-trees/benchmarks/) across a unified geometric API *without* inflating your package's dependency chain by hundreds of megabytes (for comparison, `scipy` is ~40 MB, `scikit-learn` + `scipy` ~50 MB, `numba`/`llvmlite` ~45 MB, and `torch` > 800 MB).

**[Documentation](https://peekxc.github.io/spatial-trees/)** · **[Trees Overview](https://peekxc.github.io/spatial-trees/trees/)** · **[Benchmarks](https://peekxc.github.io/spatial-trees/benchmarks/)** · **[Live WASM Playground](https://peekxc.github.io/spatial-trees/playground/)**

## What's Included

| Category | Components |
|---|---|
| **Spatial & Metric Trees** | [`KdTree`](https://peekxc.github.io/spatial-trees/trees/kdtree/) (Lₚ, sliding-midpoint/median, vEB layout), [`CoverTree`](https://peekxc.github.io/spatial-trees/trees/covertree/) (dynamic general metrics), [`GreedyTree`](https://peekxc.github.io/spatial-trees/trees/greedy_tree/) (r-nets, (1+ε)-NN), [`SplitTree`](https://peekxc.github.io/spatial-trees/trees/split_tree/) (O(d n log n) fair splits), [`QuadTree`](https://peekxc.github.io/spatial-trees/trees/quadtree/) (2D queries & multipole summaries) |
| **Ordered & Interval Trees** | [`SpatialBTree` / `BTree`](https://peekxc.github.io/spatial-trees/trees/btree/) (dynamic Morton/Hilbert 2D boxes & 1D order statistics), [`SegmentTree`](https://peekxc.github.io/spatial-trees/trees/segment_tree/) (elementary intervals, union measure, lazy range ops), [`IntervalTree`](https://peekxc.github.io/spatial-trees/trees/interval_tree/) (O(log m + k) stabbing & overlap) |
| **Geometric Algorithms** | [Metrics](https://peekxc.github.io/spatial-trees/algorithms/metrics/) (Lₚ, haversine, cosine, Canberra, Hellinger, Jensen–Shannon, precomputed, mutual reachability), [Dual-Tree Traversals](https://peekxc.github.io/spatial-trees/algorithms/dual_tree/), [WSPD](https://peekxc.github.io/spatial-trees/algorithms/wspd/) (closest pairs, t-spanners, diameter), [Metric MST](https://peekxc.github.io/spatial-trees/algorithms/mst/) (Dual-Tree Borůvka & matrix-free Prim), [Kernel Sums](https://peekxc.github.io/spatial-trees/algorithms/kernel_sums/) (order-0/2 Barnes-Hut), [NN-Descent](https://peekxc.github.io/spatial-trees/algorithms/nn_descent/) (high-D approximate k-NN) |

## Installation

Install from source (requires a Rust toolchain and Python 3.12+):

```sh
# Single-threaded minimal build (only runtime dependency: NumPy)
pip install .

# Optional Rayon multi-threading for batch queries and Barnes-Hut
pip install . --config-settings=build-args="--features=parallel"
```

In Rust, depend on `crates/spatial_trees-core` directly (zero Python/FFI dependencies, `wasm32-unknown-unknown`-clean; enable `features = ["parallel"]` for Rayon).

## Quickstart

```python
import numpy as np
from spatial_trees import CoverTree, KdTree, mst

# 1. Exact Euclidean k-NN and radius queries
rng = np.random.default_rng(0)
pts = rng.uniform(-1.0, 1.0, size=(500, 3))
tree = KdTree(pts)
res = tree.query_knn([[0.0, 0.0, 0.0]], k=5)

# 2. General metric spaces (spherical geodesic)
cities = np.radians([[42.36, -71.06], [40.71, -74.01], [51.51, -0.13], [35.68, 139.65]])
ct = CoverTree(cities, metric="haversine")
nearest = ct.query_knn(cities[[0]], k=2)
print(np.round(nearest.distances[0] * 6371.0, 1))  # [0.0, 306.1] km

# 3. Exact Euclidean or general-metric Minimum Spanning Tree
tree_mst = mst(pts[:, :2])
print(len(tree_mst.edges), round(tree_mst.total_weight, 3))
```

## Benchmarks

Every benchmark suite validates exact output agreement against reference baselines (`scipy`, `pykdtree`, `scikit-learn`, `PyKeOps`, `pynndescent`, `fast-hdbscan`, `kiddo`, `rstar`, and `memray` heap profiling). Highlights include:

- **2D fixed-radius search (1T):** `QuadTree` runs 2.2× faster than `scipy.cKDTree` while returning contiguous CSR arrays.
- **Parallel batch k-NN (`--features parallel`):** `KdTree` scales 10×–16× across cores, outpacing `scipy.cKDTree(workers=-1)` and matching OpenMP `pykdtree` by d = 8.
- **Low-intrinsic manifolds (1T):** `GreedyTree` is the fastest exact index on a rotated 2D torus in ℝ¹⁰⁰.
- **Metric MSTs & Barnes-Hut:** Dual-Tree Borůvka speeds up 2D/geodesic MSTs over matrix-free Prim, and order-2 Barnes-Hut achieves up to 28× speedups over CPU `PyKeOps` at < 5e-3 relative L2 error.

See the full methodology, plots, and candid caveats on the **[Benchmarks](https://peekxc.github.io/spatial-trees/benchmarks/)** pages.

## Workspace Layout & Development

- `crates/spatial_trees-core` — standalone pure-Rust crate (zero Python/FFI dependencies, `wasm32`-clean).
- `crates/spatial_trees-py` — PyO3 (`abi3-py312`) + `rust-numpy` extension exposing `spatial_trees._core`.
- `crates/spatial_trees-wasm` — `wasm-bindgen` WebAssembly bindings for the interactive browser playground.
- `src/spatial_trees` — typed Python API (`py.typed` and `_core.pyi`).
- `tests` — Python unit and mathematical invariant test suite.
- `benchmarks` — reproducible Python, ecosystem, and `memray` benchmark scripts.
- `docs` — Zensical documentation site with KaTeX math, executable figures, and live WASM playground.

```sh
just setup
just develop                      # single-threaded release build
just develop --features parallel  # enable optional Rayon parallelism
just check                        # Rust + Python formatting, lints, types, DAG, tests
just docs                         # build static Zensical site
```
