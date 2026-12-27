# Proximity Search Benchmarks

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/benches/kdtree_bench.rs" title="Rust module spatial_trees_core proximity benches"><span class="mt-badge-key">rust</span><span class="mt-badge-val">kdtree·cover·greedy·nnd</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/kdtree (35.1 KB gz)"><span class="mt-badge-key">wasm/kdtree</span><span class="mt-badge-val">35.1 KB gz</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/metric-trees (59.5 KB gz)"><span class="mt-badge-key">wasm/metric-trees</span><span class="mt-badge-val">59.5 KB gz</span></a>
</p>

This page benchmarks the proximity indices in `spatial-trees` against standard Python and Rust peers, grouping methods that share the same geometric assumptions so every comparison is direct. Every exact run verifies returned indices and distances against a brute-force reference (`atol=1e-10`) before timings are recorded, and you can expand **Data table** beneath any chart for exact latencies and build costs[^env].

```python exec="on" html="1" session="prox"
# markdown-exec: hide
import importlib

import docs._bench_charts as _bc
import docs._prox_views as _pv

importlib.reload(_bc)
importlib.reload(_pv)

from docs._prox_views import (
    render_approx_tab,
    render_euclid_primary,
    render_memory_primary,
    render_non_lp_primary,
    render_radius_primary,
    render_rust_crates_primary,
    render_threading_primary,
    render_torus_primary,
)
```

## Euclidean $k$-NN

For Euclidean point clouds, axis-aligned trees partition space directly along coordinates and stay fast into moderate dimensions before exact $O(n^2)$ scans catch up. The plots below compare [KdTree][spatial_trees.kdtree.KdTree] and [QuadTree][spatial_trees.quadtree.QuadTree] against `pykdtree`, `scipy.cKDTree`, `sklearn.KDTree`, and fused `PyKeOps` scans[^jit] on 10,000 points across dimensions $d = 2$ to $16$ (512 queries, $k = 10$, single-threaded).

=== "Clustered"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_euclid_primary("exact_clustered", "Clustered Gaussian Mixture"))
    ```

=== "Uniform"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_euclid_primary("exact_uniform", "Uniform Hypercube"))
    ```

## Metric spaces & manifolds

When distances are spherical, angular, or statistical, coordinate-splitting trees like k-d trees no longer apply, so you can use [CoverTree][spatial_trees.covertree.CoverTree] or [GreedyTree][spatial_trees.greedy_tree.GreedyTree] instead. Because both structures prune solely with metric balls and the triangle inequality, they also adapt to low-dimensional manifolds embedded in high ambient dimensions where axis-aligned splits degrade. Across the non-$L_p$ spaces below ($n = 4{,}000$, $m = 256$, $k = 10$), `CoverTree` builds 2–50× faster than `GreedyTree`, and `sklearn.BallTree` is included in the data table for the two metrics it supports (`haversine` and `canberra`).

=== "Non-$L_p$ metrics"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_non_lp_primary())
    ```

=== "2D torus in $\mathbb{R}^{20 \dots 100}$"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_torus_primary())
    ```

## Radius search & multi-threading

Beyond fixed-$k$ queries, many spatial workflows ask for all neighbors within a distance threshold or dispatch large query batches across multiple CPU cores. Fixed-radius queries in `spatial-trees` return sorted CSR arrays (while `count_radius` skips neighbor allocation altogether), and enabling `--features parallel` activates Rayon multi-threading on batches above 256 queries[^rayon].

=== "Fixed-radius (1T)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_radius_primary())
    ```

=== "Multi-threaded (1T → MT)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_threading_primary())
    ```

## Memory footprint

To show how index memory trades off against search speed, each structure is constructed inside `memray.Tracker` after the `float64` input array is allocated, reporting peak build memory (excluding the input array) alongside single-threaded query latency. By default, `KdTree` copies coordinates into leaf order for contiguous scans; passing `copy_data=False` borrows the caller's array instead. In 16D, exact Clarkson construction in `GreedyTree` builds a temporary neighbor graph that peaks near 85 MB, which you can avoid with `approx > 1.0` or `method="gonzalez"`.

=== "2D ($n = 50{,}000$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_memory_primary("2d_50k"))
    ```

=== "16D ($n = 20{,}000$)"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_memory_primary("16d_20k"))
    ```

## High-dimensional approximate search

In higher dimensions where exact spatial trees approach linear scans, approximate neighbor graphs trade a small amount of recall for substantially faster queries. The curves below trace Recall@10 against query latency on 10,000 clustered points ($m = 512$, $k = 10$, single-threaded), with exact `KdTree` drawn as a dashed reference line. Because `pynndescent` is timed after Numba JIT compilation[^jit] and uses roughly 4.4× more peak heap in 16D, [NNDescent][spatial_trees.nn_descent.NNDescent] offers an alternative with zero JIT warm-up and native Rust and WebAssembly portability.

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

=== "$d = 128$"

    ```python exec="on" html="1" session="prox"
    # markdown-exec: hide
    print(render_approx_tab(128))
    ```

## Pure-Rust crates

If you are calling `spatial_trees-core` directly from Rust without Python bindings, you can compare it against native Rust spatial crates on 10,000 uniform points ($m = 512$, $k = 10$, single-threaded, `float64`). Note that `kiddo` fixes dimensionality at compile time via a const generic (`const D`), whereas `spatial_trees::KdTree` and `rstar` accept dynamic dimensions at runtime.

```python exec="on" html="1" session="prox"
# markdown-exec: hide
print(render_rust_crates_primary())
```

??? info "Benchmark setup & reproduction"
    | Parameter | Setting | Rationale |
    |---|---|---|
    | Precision | `float64` everywhere | Avoids `float32` bandwidth skew; enables `atol=1e-10` verification |
    | Index defaults | `leaf_size=16`, `base=1.3`, `n_neighbors=15` | Library defaults without per-dataset tuning |
    | Query sampling | Shared centers / QR basis for reference and queries | Prevents out-of-distribution distortion in radius and ANN recall |
    | Timing | 1 warm-up + 5 reps (3 for slow high-$d$), median + IQR | Dampens OS scheduling jitter (hover cells for IQR) |
    | Isolation | Separate subprocesses (`RAYON/OMP=1` vs. all cores; `memray`) | Prevents thread-pool or allocator free-list bleed |

    Reproduce `benchmarks/results/proximity.json`, rebuild tables/plots, or compare against the saved baseline:

    ```bash
    just bench-data proximity                    # Regenerate proximity.json
    just bench-docs proximity                    # Regenerate proximity.json and rebuild docs tables/figures
    just bench-tables                            # Rebuild docs tables/figures from existing JSON snapshots
    just baseline-compare --suite proximity      # Compare against benchmarks/results/baseline.json
    ```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`, `float64`; single-threaded (`1T`) unless marked `MT`. Synthetic clouds isolate individual geometric regimes cleanly, though real embeddings often mix hubs and varying local dimension.
[^jit]: `PyKeOps` (C++ compilation) and `pynndescent` (Numba LLVM JIT) incur multi-second first-call compilation that is excluded by warm-up passes; `pynndescent` JIT also runs before `memray.Tracker` starts.
[^rayon]: Multi-threaded query dispatch activates only above `PAR_THRESHOLD = 256` query rows so small batches incur no thread-pool synchronization cost.
