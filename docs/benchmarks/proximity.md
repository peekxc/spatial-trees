# Proximity Search Benchmarks

--8<-- "docs/_includes/attribution.html"

Exact and approximate proximity benchmarks emphasizing `spatial-trees`'s primary workloads—2D/3D and low-dimensional Euclidean clouds ($d \le 6$), low-intrinsic manifolds, non-$L_p$ metric spaces, fixed-radius queries, Rayon multi-threading, and `memray` memory footprints. Every exact timing verifies neighbor indices and distances (`atol=1e-10`) against reference baselines[^env].

```python exec="on" html="1" session="prox"
# markdown-exec: hide
import importlib

import docs._bench_charts as _bc
import docs._prox_views as _pv

importlib.reload(_bc)
importlib.reload(_pv)

from docs._prox_views import (
    render_anisotropic_primary,
    render_approx_tab,
    render_euclid_deep_dive,
    render_euclid_primary,
    render_layout_leaf_primary,
    render_memory_bars,
    render_memory_primary,
    render_non_lp_primary,
    render_overview_kpis,
    render_radius_primary,
    render_rust_crates_bar,
    render_rust_crates_table,
    render_threading_primary,
)

print(render_overview_kpis())
```

## Exact $k$-NN by dataset

Each tab shows a one-line takeaway, a compact single-threaded (`1T`, `float64`, $k = 10$) table with hover tooltips for build time and IQR, and one primary scaling plot. Higher ambient dimensions ($d = 8 \dots 16$) and build-vs-query breakdowns sit in collapsed drawers below each primary view.

=== "Clustered ($d \le 6$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(
        render_euclid_primary(
            "exact_clustered",
            "Clustered Gaussian Mixture (d ≤ 6)",
            "In 2D–6D clustered data (12 Gaussian centers, σ=0.8), <code>QuadTree</code> "
            "(2D) and <code>KdTree</code> stay within ~1.2–1.5× of <code>scipy.cKDTree</code> "
            "single-threaded while pulling ahead in parallel and radius queries.",
            dims=(2, 3, 4, 6),
        )
    )
    ```

    ??? info "Higher ambient dimensions ($d = 8, 12, 16$) & build-time breakdown"
        ```python exec="on" html="1" session="prox"
        # markdown-exec: hide
        print(
            render_euclid_deep_dive(
                "exact_clustered",
                "Clustered Gaussian Mixture",
                high_dims=(8, 12, 16),
                stack_dim=6,
            )
        )
        ```

=== "Uniform ($d \le 6$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(
        render_euclid_primary(
            "exact_uniform",
            "Uniform Hypercube (d ≤ 6)",
            "Uniform data in [-1, 1]<sup>d</sup> is the hardest exact regime: "
            "<code>QuadTree</code> leads <code>scipy.cKDTree</code> in 2D, while "
            "<code>KdTree</code> tracks <code>scipy</code> closely up to d=6 and overtakes at d≥8.",
            dims=(2, 3, 4, 6),
        )
    )
    ```

    ??? info "Higher ambient dimensions ($d = 8, 12, 16$) & build-time breakdown"
        ```python exec="on" html="1" session="prox"
        # markdown-exec: hide
        print(
            render_euclid_deep_dive(
                "exact_uniform",
                "Uniform Hypercube",
                high_dims=(8, 12, 16),
                stack_dim=6,
            )
        )
        ```

=== "2D Torus ($\mathbb{R}^{20 \dots 100}$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(
        render_euclid_primary(
            "exact_torus",
            "Embedded 2D Torus (intrinsic d_D = 2)",
            "On a rotated 2D torus in ℝ<sup>d</sup>, <code>GreedyTree</code> rises only 1.6× "
            "from d=20 to d=100 and finishes fastest overall at d=100 (1.97 ms), while "
            "axis-aligned trees degrade ~8×.",
            dims=(20, 40, 64, 100),
            chart_keys=(
                "greedytree",
                "covertree",
                "kdtree",
                "pykdtree",
                "scipy_ckdtree",
                "sklearn_balltree",
            ),
            x_title="Ambient dimension d (intrinsic dim = 2)",
        )
    )
    ```

    ??? info "Build + query breakdown at $d = 100$"
        ```python exec="on" html="1" session="prox"
        # markdown-exec: hide
        print(
            render_euclid_deep_dive(
                "exact_torus",
                "Embedded 2D Torus",
                high_dims=(),
                stack_dim=100,
            )
        )
        ```

=== "Non-$L_p$ Metrics"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_non_lp_primary())
    ```

=== "Anisotropic ($d = 4, 8$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_anisotropic_primary())
    ```

## Radius & parallel scaling

Fixed-radius queries return contiguous CSR arrays (or $O(1)$ subtree counts via `count_radius`), while multi-threaded benchmarks isolate `1T` against all-core execution (`--features parallel`, OpenMP, `workers=-1`) in separate subprocesses.

=== "Fixed-Radius ($d = 2, 3, 6$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_radius_primary())
    ```

=== "1T vs. Multi-Threaded"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_threading_primary())
    ```

=== "Layout & Leaf Size (3D)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_layout_leaf_primary())
    ```

## Memory footprint (`memray`)

Each index is constructed in a fresh subprocess wrapped by `memray.Tracker` after pre-allocating the raw `float64` coordinate array. Hover any cell for bytes per point, peak-to-retained ratio, and uninstrumented build latency.

=== "2D ($n = 50{,}000$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_memory_primary("2d_50k"))
    ```

    ??? info "Retained vs. peak build heap bar chart"
        ```python exec="on" html="1" session="prox"
        # markdown-exec: hide
        print(render_memory_bars("2d_50k"))
        ```

=== "3D ($n = 50{,}000$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_memory_primary("3d_50k"))
    ```

    ??? info "Retained vs. peak build heap bar chart"
        ```python exec="on" html="1" session="prox"
        # markdown-exec: hide
        print(render_memory_bars("3d_50k"))
        ```

=== "16D ($n = 20{,}000$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_memory_primary("16d_20k"))
    ```

    ??? info "Retained vs. peak build heap bar chart"
        ```python exec="on" html="1" session="prox"
        # markdown-exec: hide
        print(render_memory_bars("16d_20k"))
        ```

## High-dimensional approximate search

In higher ambient dimensions where exact pruning slows down, [NNDescent][spatial_trees.nn_descent.NNDescent] trades controllable recall for fast graph beam search without JIT warm-up ($n = 10{,}000$, $m = 512$, $k = 10$, 24 clusters with $\sigma = 1.2$, `1T`).

=== "$d = 32$"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_approx_tab(32))
    ```

=== "$d = 64$"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_approx_tab(64))
    ```

??? info "Higher dimension ($d = 128$)"
    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_approx_tab(128))
    ```

## Rust crate comparison

Pure-Rust exact $k$-NN ($n = 10{,}000$ uniform, $m = 512$, $k = 10$, `1T`, `float64`). `kiddo` specializes dimensionality at compile time (`const D`) for faster builds, while dynamic-dimension `spatial_trees::KdTree` matches `rstar` in 2D and leads query latency at $d = 8$.

```python exec="on" html="1" session="prox"
# markdown-exec: hide
print(render_rust_crates_table())
```

??? info "Build + query breakdown at $d = 8$"
    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_rust_crates_bar())
    ```

## Experimental design & caveats

Key limitations and trade-offs to keep in mind when reading these measurements:

- **Where external libraries win:** `pykdtree` uses an unrolled C + OpenMP Euclidean-only kernel and leads raw single-threaded low-$d$ $k$-NN; `kiddo` leverages compile-time `const D` arrays for 4–5× faster Rust builds; `sklearn.BallTree` is faster than `CoverTree` and `GreedyTree` on low-$d$ `haversine` and `canberra`; `pynndescent` leads raw query speed at ~90–96% recall after Numba JIT compilation; at $n > 10^6$ in high dimensions, dedicated SIMD/GPU ANN libraries (`faiss`, `hnswlib`) will outperform general-purpose trees.
- **Coordinate ownership vs. retained heap:** `spatial-trees` stores an internal permuted `float64` coordinate copy for contiguous leaf scans (which appears in `memray` retained bytes), whereas `scipy.cKDTree` and `pykdtree` borrow the caller's input buffer without copying.
- **Rayon batch threshold:** Parallel dispatch (`--features parallel`) activates only when a query batch exceeds `PAR_THRESHOLD = 256`; smaller batches run single-threaded to avoid thread-pool synchronization overhead.
- **JIT warm-up exclusions:** Both `PyKeOps` (C++ compilation) and `pynndescent` (Numba LLVM JIT) incur multi-second first-call overhead excluded by warm-up passes, and `pynndescent`'s JIT runs before entering `memray.Tracker` so compiler tables are not billed to index memory.
- **Synthetic vs. real data:** Gaussian clusters, uniform cubes, anisotropic tails, and rotated tori isolate specific geometric phenomena cleanly; real embeddings often combine hubs, outliers, and varying local intrinsic dimension, so benchmark on your target distribution.

??? info "Matched hyperparameters & measurement protocol"
    | Parameter | Setting | Rationale |
    |---|---|---|
    | Precision | `float64` everywhere | Avoids `float32` bandwidth skew; enables `atol=1e-10` verification |
    | Leaf / index defaults | `leaf_size=16`, `base=1.3`, `n_neighbors=15` | Matches library defaults without per-dataset hand-tuning |
    | Query distribution | Shared centers / QR basis for reference and queries | Prevents out-of-distribution distortion in radius and ANN recall |
    | Timing | 1 warm-up + 5 reps (3 for slow high-$d$), median + IQR | Dampens OS scheduling jitter (hover cells for IQR) |
    | Thread & heap isolation | Separate subprocesses (`RAYON/OMP=1` vs. all cores; `memray`) | Avoids cross-run thread-pool or allocator free-list bleed |

??? info "Reproducing these results"
    All tables and plots render directly from `benchmarks/results/proximity.json`. Regenerate the full verified dataset with:

    ```bash
    uv run --no-project --refresh-package spatial-trees \
        --config-settings-package 'spatial-trees:build-args=--features=parallel' \
        --with-editable . --with scipy --with pykdtree --with scikit-learn \
        --with pykeops --with pynndescent --with memray \
        python benchmarks/bench_proximity.py
    ```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`, `float64`; single-threaded (`1T`) unless marked `MT`.
