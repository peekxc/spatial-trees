---
icon: lucide/house
hide:
  - toc
---

<div class="mt-hero-header">
  <h1 class="mt-hero-logo">
--8<-- "docs/assets/logo.svg"
  </h1>
  <p class="mt-hero-tagline"><em>Spatial, metric, and interval trees and algorithms for Python, Rust, and WebAssembly.</em></p>
--8<-- "docs/_includes/badges/hero.html"
</div>

--8<-- "docs/_includes/attribution.html"

`spatial-trees` provides _tree-based data structures_ and _algorithms_ for common computational geometry problems on data of low intrinsic dimension, including proximity search, metric minimum spanning trees, hierarchical kernel sums, and range queries.

You shouldn't need to install half the scientific Python ecosystem[^1] to query a nearest-neighbor or build a spanning tree.
Backed by a cache-friendly Rust core, `spatial-trees` provides [competitive performance](benchmarks/index.md) *without* a JIT compiler or hundreds of megabytes of dependencies[^2]. It ships as a standalone Rust crate, a ~1 MB NumPy-only Python wheel, and independent WebAssembly modules.

You can try the WASM modules live in the [Playground](playground/).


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

Install prebuilt wheels from [PyPI](https://pypi.org/project/spatial-trees/) (Python 3.12+, NumPy only):

=== "pip"

    ```bash
    pip install spatial-trees
    ```

=== "uv"

    ```bash
    uv pip install spatial-trees
    ```

=== "Parallel (Rayon)"

    ```bash
    # Build from source with Rayon multi-threading (requires a Rust toolchain)
    pip install spatial-trees --no-binary=spatial-trees --config-settings=build-args="--features=parallel"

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

=== "Proximity"

    ```python exec="on" source="material-block" session="home-kd"
    import numpy as np
    from spatial_trees import KdTree

    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0, 1.0, size=(200, 2))
    tree = KdTree(pts)
    knn = tree.query_knn([[0.0, 0.0]], k=4)
    rad = tree.query_radius([[0.0, 0.0]], radius=0.35)
    box = tree.query_box([-0.25, -0.25], [0.25, 0.25])
    print("k-NN ids:", knn.indices[0].tolist())
    print("k-NN dists:", np.round(knn.distances[0], 3).tolist())
    print(f"radius hits={len(rad.row(0)[0])}, box hits={len(box)}")
    ```

=== "Metrics"

    ```python exec="on" source="material-block" session="home-ct"
    import numpy as np
    from spatial_trees import CoverTree, GreedyTree

    cities = np.radians([[42.36, -71.06], [40.71, -74.01], [51.51, -0.13], [35.68, 139.65]])
    ct = CoverTree(cities, metric="haversine")
    res = ct.query_knn(cities[[0]], k=2)
    print("haversine (km):", np.round(res.distances[0] * 6371.0, 1))

    gt = GreedyTree(cities, metric="haversine")
    print("r-net (0.5 rad):", gt.net_at_radius(0.5).tolist())
    ```

=== "MST"

    ```python exec="on" source="material-block" session="home-mst"
    import numpy as np
    from spatial_trees import MutualReachability, mst

    rng = np.random.default_rng(4)
    pts = rng.normal(size=(500, 2))
    emst = mst(pts)
    mr = mst(pts, metric=MutualReachability(k=5))
    print(f"Euclidean MST: weight={emst.total_weight:.3f}, rounds={emst.stats.rounds}")
    print(f"Mutual-reach MST: weight={mr.total_weight:.3f}, rounds={mr.stats.rounds}")
    ```

=== "WSPD"

    ```python exec="on" source="material-block" session="home-wspd"
    import numpy as np
    from spatial_trees import SplitTree, Wspd, closest_pair, t_spanner

    rng = np.random.default_rng(7)
    pts = rng.uniform(-5.0, 5.0, size=(120, 2))
    st = SplitTree(pts)
    w = Wspd(st, s=2.5)
    cp = closest_pair(w)
    sp = t_spanner(st, t=2.0)
    print(f"WSPD pairs={w.n_pairs}, closest_pair={cp}, 2-spanner edges={len(sp.edges)}")
    ```

=== "Kernel Sums"

    ```python exec="on" source="material-block" session="home-ker"
    import numpy as np
    from spatial_trees import Gaussian, InverseSquare, QuadTree, dual_kernel_sum

    rng = np.random.default_rng(2)
    pts = rng.uniform(-4.0, 4.0, size=(200, 2))
    qt = QuadTree(pts, leaf_size=4)
    bh = qt.barnes_hut(kernel=InverseSquare(0.25), order=2, theta=0.5)
    fmm = dual_kernel_sum(qt, kernel=Gaussian(1.5), order=1, theta=0.5)
    print(f"Barnes-Hut shape={bh.values.shape}, far_evals={bh.far_field_evals}")
    print(f"Taylor FMM shape={fmm.values.shape}, m2l={fmm.m2l_evals}")
    ```

=== "NN-Descent"

    ```python exec="on" source="material-block" session="home-nnd"
    import numpy as np
    from spatial_trees import NNDescent

    rng = np.random.default_rng(11)
    pts = rng.normal(size=(400, 32))
    queries = rng.normal(size=(8, 32))
    idx = NNDescent(pts, n_neighbors=12, metric="cosine", seed=7)
    res = idx.query_knn(queries, k=5, epsilon=0.15)
    print(f"32D cosine shape={res.indices.shape}, iters={idx.stats.iterations}")
    ```

=== "Ordered"

    ```python exec="on" source="material-block" session="home-ord"
    from spatial_trees import IntervalTree, SegmentTree, SpatialBTree

    st = SegmentTree([3.0, 1.0, 4.0, 1.0, 5.0, 9.0])
    st.range_add(1, 4, 2.0)
    it = IntervalTree([(0.0, 3.0), (2.0, 5.0), (4.0, 7.0)])
    sbt = SpatialBTree([[1.0, 2.0], [5.0, 5.0]], bounds=(0.0, 0.0, 10.0, 10.0))
    sbt.insert([4.2, 5.1])
    print("sum[1, 5):", st.query(1, 5), "stab(2.5):", it.stab(2.5).tolist())
    print("box hits:", sbt.query_box([3.0, 3.0], [6.0, 6.0]).tolist())
    ```

Compare every index side by side on the [Trees overview](trees/), inspect latency and `memray` footprints in [Benchmarks](benchmarks/), or experiment live in the browser [Playground](playground/).

[^1]: Covering these operations in Python typically spans several packages and their transitive stacks: `scipy` for $k$-d trees, `scikit-learn` (`scipy`, `joblib`, `threadpoolctl`) for ball trees, and `pynndescent` or `fast-hdbscan` (`numba`, `llvmlite`, `scikit-learn`, `scipy`) for metric neighbor graphs and dual-tree MSTs, and so on.
[^2]: For comparison, `scipy` (~40 MB), `scikit-learn` + `scipy` (~50 MB), `numba`/`llvmlite` (~45 MB), and [PyTorch](https://pypi.org/project/torch/#files) (> 800 MB) each dwarf a ~1 MB compiled wheel.