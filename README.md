<div align="center">
  <img src="docs/assets/logo.svg" alt="spatial-trees" width="360">

  <p><em>Spatial, metric, and interval trees and algorithms for Python, Rust, and WebAssembly.</em></p>

  <p>
    <a href="https://github.com/peekxc/spatial-trees/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=" alt="CI"></a>
    <a href="https://peekxc.github.io/spatial-trees/"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/docs.yml?branch=main&style=flat-square&logo=zensical&logoColor=white&label=" alt="Docs"></a>
    <a href="https://github.com/peekxc/spatial-trees/releases"><img src="https://img.shields.io/badge/-v0.1.5-ea580c?style=flat-square&logo=pypi&logoColor=white" alt="Version"></a>
    <a href="https://github.com/peekxc/spatial-trees/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/-3.12--3.14-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
    <a href="https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core"><img src="https://img.shields.io/badge/-spatial__trees--core-dea584?style=flat-square&logo=rust&logoColor=black" alt="Rust"></a>
    <a href="https://peekxc.github.io/spatial-trees/playground/"><img src="https://img.shields.io/badge/-%3C%2075%20KB%20gzip%20%2F%20module-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASM"></a>
    <a href="https://github.com/peekxc/spatial-trees/blob/main/LICENSE"><img src="https://img.shields.io/badge/-Apache--2.0-16a34a?style=flat-square&logo=apache&logoColor=white" alt="License"></a>
  </p>
</div>

`spatial-trees` provides _tree-based data structures_ and _algorithms_ for common computational geometry problems on data of low intrinsic dimension, including proximity search, metric minimum spanning trees, hierarchical kernel sums, and range queries.

You shouldn't need to install half the scientific Python ecosystem[^1] to query a nearest-neighbor or build a spanning tree.
Backed by a cache-friendly Rust core, `spatial-trees` provides [competitive performance](https://peekxc.github.io/spatial-trees/benchmarks/) *without* a JIT compiler or hundreds of megabytes of dependencies[^2]. It ships as a standalone Rust crate, a ~1 MB NumPy-only Python wheel, and independent WebAssembly modules that you can try live in the **[Playground](https://peekxc.github.io/spatial-trees/playground/)**.

**[Documentation](https://peekxc.github.io/spatial-trees/)** · **[Trees](https://peekxc.github.io/spatial-trees/trees/)** · **[Benchmarks](https://peekxc.github.io/spatial-trees/benchmarks/)** · **[Playground](https://peekxc.github.io/spatial-trees/playground/)**

## What's Included

| Family | Structures & Algorithms |
|---|---|
| **Spatial & Metric Trees** | [`KdTree`](https://peekxc.github.io/spatial-trees/trees/kdtree/), [`CoverTree`](https://peekxc.github.io/spatial-trees/trees/covertree/), [`GreedyTree`](https://peekxc.github.io/spatial-trees/trees/greedy_tree/), [`SplitTree`](https://peekxc.github.io/spatial-trees/trees/split_tree/), [`QuadTree`](https://peekxc.github.io/spatial-trees/trees/quadtree/) |
| **Ordered & Interval Trees** | [`SpatialBTree` / `BTree`](https://peekxc.github.io/spatial-trees/trees/btree/), [`SegmentTree`](https://peekxc.github.io/spatial-trees/trees/segment_tree/), [`IntervalTree`](https://peekxc.github.io/spatial-trees/trees/interval_tree/) |
| **Algorithms** | [Metrics](https://peekxc.github.io/spatial-trees/algorithms/metrics/), [Nearest Neighbors](https://peekxc.github.io/spatial-trees/algorithms/nearest_neighbors/), [Dual-Tree](https://peekxc.github.io/spatial-trees/algorithms/dual_tree/), [WSPD](https://peekxc.github.io/spatial-trees/algorithms/wspd/), [MST](https://peekxc.github.io/spatial-trees/algorithms/mst/), [Kernel Sums](https://peekxc.github.io/spatial-trees/algorithms/kernel_sums/), [NN-Descent](https://peekxc.github.io/spatial-trees/algorithms/nn_descent/) |

## Installation

Install prebuilt wheels from [PyPI](https://pypi.org/project/spatial-trees/) (Python 3.12+, NumPy only):

```sh
# Prebuilt wheel (single-threaded, NumPy only)
pip install spatial-trees

# Optional Rayon parallelism (builds from source; requires a Rust toolchain)
pip install spatial-trees --no-binary=spatial-trees --config-settings=build-args="--features=parallel"
```

In Rust, depend on `spatial_trees-core` directly (`wasm32-unknown-unknown`-clean; add `features = ["parallel"]` for Rayon).

## Quickstart

```python
import numpy as np
from spatial_trees import CoverTree, InverseSquare, KdTree, QuadTree, SegmentTree, mst

# Exact Euclidean k-NN, radius graph, and box range
pts = np.random.default_rng(0).uniform(-1.0, 1.0, size=(300, 2))
kd = KdTree(pts)
knn = kd.query_knn([[0.0, 0.0]], k=5)
rad = kd.query_radius([[0.0, 0.0]], radius=0.35)

# General metric spaces (spherical geodesic)
cities = np.radians([[42.36, -71.06], [40.71, -74.01], [51.51, -0.13], [35.68, 139.65]])
geo = CoverTree(cities, metric="haversine").query_knn(cities[[0]], k=2)

# Exact metric MST (Dual-Tree Borůvka) & order-2 Barnes-Hut kernel sums
tree_mst = mst(pts)
forces = QuadTree(pts).barnes_hut(kernel=InverseSquare(0.25), order=2, theta=0.5)

# Lazy 1D range queries
st = SegmentTree([3.0, 1.0, 4.0, 1.0, 5.0, 9.0])
st.range_add(1, 4, 2.0)
print(f"mst={tree_mst.total_weight:.3f}, sum[1,5)={st.query(1, 5)}")
```

## Development

```sh
just setup              # install dev and docs dependencies
just develop            # build Rust extension (add --features parallel for Rayon)
just check              # Rust + Python formatting, lints, types, DAG, and tests
just docs               # build Zensical documentation site
just bump [patch|minor|major] [--dry-run|--tag|--release]
```

[^1]: Covering these operations in Python typically spans several packages and their transitive stacks: `scipy` for $k$-d trees, `scikit-learn` (`scipy`, `joblib`, `threadpoolctl`) for ball trees, and `pynndescent` or `fast-hdbscan` (`numba`, `llvmlite`, `scikit-learn`, `scipy`) for metric neighbor graphs and dual-tree MSTs, and so on.

[^2]: For comparison, `scipy` (~40 MB), `scikit-learn` + `scipy` (~50 MB), `numba`/`llvmlite` (~45 MB), and [PyTorch](https://pypi.org/project/torch/#files) (> 800 MB) each dwarf a ~1 MB compiled wheel.