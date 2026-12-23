---
hide:
  - toc
---

# Benchmarks

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core/benches" title="Rust module spatial_trees_core benches"><span class="mt-badge-key">rust</span><span class="mt-badge-val">benches</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/* (21.8–59.5 KB gz)"><span class="mt-badge-key">wasm/*</span><span class="mt-badge-val">21.8–59.5 KB gz</span></a>
</p>

`spatial-trees` targets one portable Rust core compiled to a ~1 MB Python wheel (NumPy only) and tree-shakable WebAssembly submodules (22–60 KB gzip each). Each benchmark suite compares data structures only against peers that solve the same problem under the same assumptions, verifies output equivalence before timing, and reports where specialized libraries win[^env].

## Suites

<div class="grid cards" markdown>

- **[Proximity Search](proximity.md)**

    Compare coordinate trees ($d = 2 \dots 16$), general-metric trees on non-$L_p$ spaces and embedded manifolds, fixed-radius and Rayon multi-threaded queries, `memray` peak heap footprints, high-$d$ `NNDescent`, and pure-Rust crates.

- **[Spanning Trees (MST)](mst.md)**

    Compare Dual-Tree Borůvka on Euclidean, mutual-reachability (`1T` and `MT` vs. `fast-hdbscan`), non-$L_p$, and manifold metrics, along with the crossover where matrix-free `prim_mst` overtakes trees.

- **[Kernel Sums (Barnes-Hut)](kernel_sums.md)**

    Measure approximate $O(n \log n)$ order-0 and order-2 planar sums paired with verified relative $L_2$ error, and locate the CPU crossover against exact $O(n^2)$ `PyKeOps`.

- **[Ordered & Interval Trees](ordered.md)**

    Benchmark 1D range folds, interval stabbing, order-statistic B-trees, and dynamic 2D `SpatialBTree` separately against Python/NumPy baselines and compiled Rust crates.

</div>

## Where `spatial-trees` fits

| Problem | Index | Honest trade-off vs. specialized libraries |
|---|---|---|
| Low-$d$ Euclidean $k$-NN ($d \le 6$) | `KdTree`, `QuadTree` | Faster than `scipy.cKDTree` and `sklearn.KDTree` across every dimension; `pykdtree` leads single-threaded 2D–4D builds and queries, while `KdTree` leads multi-threaded queries at $d \ge 6$ and fixed-radius CSR output. |
| Non-$L_p$ metrics & manifolds | `CoverTree`, `GreedyTree` | Works on spherical, angular, statistical, and precomputed metrics where k-d trees do not apply; `sklearn.BallTree` still builds faster and leads `canberra` where supported, while `CoverTree` builds much faster than `GreedyTree`. |
| High-$d$ approximate $k$-NN | `NNDescent` | Zero JIT warm-up and smaller peak build heap than `pynndescent`; `pynndescent` builds and queries faster after Numba compilation, and GPU/SIMD ANN libraries (`faiss`, `hnswlib`) win at $n > 10^6$. |
| Exact & mutual-reachability MST | `mst`, `prim_mst` | Dual-Tree Borůvka (`float64`) leads `fast-hdbscan` (`float32`) in 1T across 2D–8D and matches or beats it in MT; above $d \approx 14$ isotropic Euclidean (or isotropic $S^5$/$\Delta^5$), flat `prim_mst` is faster than any tree. |
| Planar kernel sums | `QuadTree.barnes_hut` | Trades $\sim 10^{-4}$ relative $L_2$ error for $O(n \log n)$ CPU scaling without a JIT compiler; `PyKeOps` is the right choice for exact sums or GPU execution. |
| Ordered 1D, intervals, dynamic 2D | `SegmentTree`, `IntervalTree`, `BTree`, `SpatialBTree` | Compiled Rust eliminates Python loop overhead over PyPI `intervaltree` and `sortedcontainers`; among Rust crates, `rstar` leads static 2D box query speed while `spatial-trees` builds faster. |

## Ecosystem matrix

| Library | Lang | WASM | Proximity | MST | Kernels | Ordered | Footprint |
|---|---|---:|---:|---:|---:|---:|---|
| **`spatial-trees`** | Rust + Py + WASM | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | ~1.0 MB whl / 22–60 KB gz per WASM module |
| `scipy.spatial` | C++ + Py | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | ~40 MB (`scipy`) |
| `pykdtree` | C + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | ~0.2 MB (OpenMP) |
| `scikit-learn` | Cython + Py | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | ~9 MB (+ `scipy`) |
| `PyKeOps` | C++/CUDA + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | Runtime C++ JIT |
| `fast-hdbscan` | Numba + Py | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | ~41 MB (`llvmlite` + `numba`) |
| `intervaltree` | Python | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Pure Python |
| `sortedcontainers` | Python | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Pure Python |
| `kiddo` | Rust | <span class="mt-yes">✓</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | Rust crate (`const D`) |
| `rstar` | Rust | <span class="mt-yes">✓</span> | <span class="mt-part">~</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Rust crate (R\*-tree) |
| `quadtree_rs` | Rust | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-no">✗</span> | <span class="mt-part">~</span> | Rust crate (`u64` grid) |

??? info "Scope notes & reproduction commands"
    - `pykdtree` is a C + OpenMP Euclidean $k$-NN tree (no radius, box, non-$L_p$, MST, or Rust/WASM).
    - `PyKeOps` evaluates exact $O(n^2)$ fused symbolic reductions (requires a runtime C++ compiler per formula signature; OpenMP flags stripped on Apple Clang where `libomp` is absent).
    - `fast-hdbscan` runs Numba `float32` parallel KD-tree Borůvka for Euclidean mutual-reachability MSTs.
    - All benchmark tables and plots render directly from verified JSON snapshots in `benchmarks/results/`. Regenerate them and rebuild the docs site with `just bench-docs` (or `just bench-data` to refresh only the JSON snapshots, accepting `all`, `proximity`, `mst`, `kernels`, or `ordered`), or run the underlying commands directly:

    ```bash
    uv run --no-project --refresh-package spatial-trees \
        --config-settings-package 'spatial-trees:build-args=--features=parallel' \
        --with-editable . --with scipy --with pykdtree --with scikit-learn \
        --with pykeops --with pynndescent --with memray \
        python benchmarks/bench_proximity.py

    uv run --no-project --refresh-package spatial-trees \
        --config-settings-package 'spatial-trees:build-args=--features=parallel' \
        --with-editable . --with scipy --with pykeops --with intervaltree \
        --with sortedcontainers --with fast-hdbscan \
        python benchmarks/bench_other_suites.py

    just rust-bench
    ```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded (`1T`) unless marked multi-threaded (`MT`).
