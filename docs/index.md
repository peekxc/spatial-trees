---
hide:
  - toc
---

<div class="mt-hero-header">
  <h1><code>spatial-trees</code></h1>
  <p class="mt-hero-tagline"><em>Spatial, metric, and interval trees and algorithms for Python, Rust, and WebAssembly.</em></p>
  <p class="mt-hero-badges">
    <a href="https://github.com/peekxc/spatial-trees/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=" alt="CI"></a>
    <a href="https://github.com/peekxc/spatial-trees/actions/workflows/docs.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/spatial-trees/docs.yml?branch=main&style=flat-square&logo=zensical&logoColor=white&label=" alt="Docs"></a>
    <a href="https://github.com/peekxc/spatial-trees/releases"><img src="https://img.shields.io/badge/-v0.1.0-ea580c?style=flat-square&logo=pypi&logoColor=white" alt="Version 0.1.0"></a>
    <a href="https://github.com/peekxc/spatial-trees/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/-3.12--3.14-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.12-3.14"></a>
    <a href="https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core"><img src="https://img.shields.io/badge/-spatial__trees--core-dea584?style=flat-square&logo=rust&logoColor=black" alt="Rust spatial_trees-core"></a>
    <a href="playground/"><img src="https://img.shields.io/badge/-22--60%20KB%20gzip%20%2F%20module-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="Modular WASM 22–60 KB gzip per submodule — open live playground"></a>
    <a href="https://github.com/peekxc/spatial-trees/blob/main/LICENSE"><img src="https://img.shields.io/badge/-Apache--2.0-16a34a?style=flat-square&logo=apache&logoColor=white" alt="Apache-2.0 License"></a>
  </p>
</div>

--8<-- "docs/_includes/attribution.html"

`spatial-trees` provides exact and approximate spatial, metric, and interval trees for common problems in computational geometry—proximity search, metric minimum spanning trees, hierarchical kernel sums, and range or interval queries. A single pure-Rust core compiles to a ~1 MB Python wheel whose only runtime dependency is NumPy, and to tree-shakable WebAssembly submodules (~22–60 KB gzipped each, or ~182 KB combined) you can try live in the [Playground](playground/).

The goal of `spatial-trees` is [competitive CPU performance](benchmarks/index.md) across a unified geometric API *without* inflating your package's dependency chain by hundreds of megabytes[^1].

=== "Trees"

    ```python exec="on" html="1"
    from docs._viz_gallery import gallery_trees_mosaic

    print(gallery_trees_mosaic())
    ```

    <p class="mt-mosaic-caption">Click any card to open its guide, or compare all structures on the <a href="trees/">Trees overview</a>.</p>

=== "Algorithms"

    ```python exec="on" html="1"
    from docs._viz_gallery import gallery_algorithms_mosaic

    print(gallery_algorithms_mosaic())
    ```

    <p class="mt-mosaic-caption">Explore supported metrics, nearest-neighbor search, dual-tree algorithms, spanning trees, kernel sums, and NN-Descent.</p>

## Quickstart

Install from source (requires a Rust toolchain and `pip` or `uv`):

=== "pip"

    ```bash
    pip install .
    ```

=== "uv"

    ```bash
    uv pip install .
    ```

=== "Parallel (Rayon)"

    ```bash
    # Enable multi-threaded tree builds, batch queries, dual-tree traversals, and kernel sums
    pip install . --config-settings=build-args="--features=parallel"

    # Or for local editable development
    just develop --features parallel
    ```

=== "Rust"

    ```toml
    [dependencies]
    spatial_trees-core = { git = "https://github.com/peekxc/spatial-trees", package = "spatial_trees-core" }
    # Optional multi-threading: features = ["parallel"]
    ```

??? info "Optional Rayon parallelism"
    Default builds compile single-threaded with no extra Rust crates (keeping both the Python wheel and WebAssembly bundle minimal). Enabling the `parallel` Cargo feature activates [Rayon](https://docs.rs/rayon) multi-threading for `KdTree`/`SplitTree`/`GreedyTree` (`method="fvm"`) builds, batch `query_knn`/`query_radius`/`count_radius` (on batches of at least 256 queries), dual-tree traversals (`dual_knn`, `dual_radius_graph`, `mst`), and hierarchical kernel sums (`barnes_hut`, `dual_kernel_sum`). Check availability at runtime with `spatial_trees.has_parallel()`, control thread count with the `RAYON_NUM_THREADS` environment variable, or enable `features = ["parallel"]` when depending on `spatial_trees-core` from Rust. WebAssembly builds leave `parallel` disabled.

Build an index and query NumPy arrays directly in Rust with the GIL released:

=== "k-d Tree"

    ```python exec="on" source="material-block" session="home-kd"
    import numpy as np
    from spatial_trees import KdTree

    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0, 1.0, size=(200, 2))
    tree = KdTree(pts)
    res = tree.query_knn([[0.0, 0.0]], k=4)
    print("nearest indices:", res.indices[0])
    print("nearest distances:", np.round(res.distances[0], 4))
    ```

=== "Cover Tree (Geodesic)"

    ```python exec="on" source="material-block" session="home-ct"
    import numpy as np
    from spatial_trees import CoverTree

    cities = np.radians([[42.36, -71.06], [40.71, -74.01], [51.51, -0.13], [35.68, 139.65]])
    ct = CoverTree(cities, metric="haversine")
    res = ct.query_knn(cities[[0]], k=2)
    print("nearest indices:", res.indices[0])
    print("distances (km):", np.round(res.distances[0] * 6371.0, 1))
    ```

=== "Metric MST"

    ```python exec="on" source="material-block" session="home-mst"
    import numpy as np
    from spatial_trees import mst

    rng = np.random.default_rng(4)
    pts = rng.normal(size=(500, 2))
    res = mst(pts)
    print(f"edges={len(res.edges)}, total_weight={res.total_weight:.3f}, rounds={res.stats.rounds}")
    ```

=== "Segment & Interval Trees"

    ```python exec="on" source="material-block" session="home-seg"
    from spatial_trees import IntervalTree, SegmentTree

    st = SegmentTree([3.0, 1.0, 4.0, 1.0, 5.0, 9.0])
    st.range_add(1, 4, 2.0)
    print("range sum [1, 5):", st.query(1, 5))

    it = IntervalTree([(0.0, 3.0), (2.0, 5.0), (4.0, 7.0)])
    print("intervals containing 2.5:", it.stab(2.5).tolist())
    ```

Compare every index side by side on the [Trees overview](trees/), inspect latency and `memray` footprints in [Benchmarks](benchmarks/), or experiment live in the browser [Playground](playground/).

[^1]: For comparison, `scipy` (~40 MB), `scikit-learn` + `scipy` (~50 MB), `numba`/`llvmlite` (~45 MB, used by `pynndescent` and `fast-hdbscan`), and [PyTorch](https://pypi.org/project/torch/#files) (> 800 MB, used by `kernox`) each dwarf a standalone ~1 MB compiled wheel.