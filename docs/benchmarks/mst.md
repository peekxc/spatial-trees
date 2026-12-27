# Spanning Trees (MST) Benchmarks

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/benches/dual_tree_bench.rs" title="Rust module spatial_trees_core::dual_tree::mst"><span class="mt-badge-key">rust</span><span class="mt-badge-val">dual_tree::mst</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/mst (57.0 KB gz)"><span class="mt-badge-key">wasm/mst</span><span class="mt-badge-val">57.0 KB gz</span></a>
</p>

This page benchmarks exact minimum spanning trees computed by Dual-Tree Borůvka ([mst][spatial_trees.mst.mst]) against matrix-free $O(n)$-memory [prim_mst][spatial_trees.mst.prim_mst] and `fast-hdbscan`. Every benchmark verifies identical total tree weights against an exact reference solver before recording timings, and you can expand **Data table** beneath any chart for exact runtimes and evaluated pair fractions[^env].

```python exec="on" html="1" session="mst"
# markdown-exec: hide
import importlib

import docs._bench_charts as _bc
import docs._suite_views as _sv

importlib.reload(_bc)
importlib.reload(_sv)

from docs._suite_views import (
    render_mst_dim_crossover,
    render_mst_metrics,
    render_mst_mreach_vs_fh,
    render_mst_scaling_2d,
    render_mst_torus,
)
```

## Scaling & mutual-reachability

In low-dimensional Euclidean space, Dual-Tree Borůvka computes the exact Euclidean or mutual-reachability minimum spanning tree without materializing an $O(n^2)$ distance matrix[^scipy_mst]. The tabs below compare `mst` against matrix-free `prim_mst` in 2D and against Numba-compiled `fast-hdbscan` (`float32`, timed after JIT warm-up[^jit]) across single-threaded (`1T`) and all-core (`MT`) runs[^wspd].

=== "2D scaling (1T)"

    ```python exec="on" html="1" session="mst"
    # markdown-exec: hide
    print(render_mst_scaling_2d())
    ```

=== "Mutual-reachability vs. `fast-hdbscan`"

    ```python exec="on" html="1" session="mst"
    # markdown-exec: hide
    print(render_mst_mreach_vs_fh())
    ```

## General metrics & high-dimensional crossover

Tree-based MST solvers accelerate spaces with low intrinsic dimension—including spherical `haversine` data and low-dimensional manifolds embedded in high ambient dimensions—whereas flat matrix-free `prim_mst` overtakes trees once ambient or intrinsic dimension suppresses pruning. Use the tabs below to inspect non-$L_p$ metrics, the Euclidean ambient-dimension crossover, and embedded 2D manifolds.

=== "Non-$L_p$ metrics ($n = 2{,}000$)"

    ```python exec="on" html="1" session="mst"
    # markdown-exec: hide
    print(render_mst_metrics())
    ```

=== "Ambient crossover ($d = 2 \dots 16$)"

    ```python exec="on" html="1" session="mst"
    # markdown-exec: hide
    print(render_mst_dim_crossover())
    ```

=== "2D torus ($d = 20 \dots 64$)"

    ```python exec="on" html="1" session="mst"
    # markdown-exec: hide
    print(render_mst_torus())
    ```

??? info "Benchmark setup & reproduction"
    All MST runs use `float64` in `spatial-trees` (`fast-hdbscan` uses `float32`, with total tree weights verified within $1.4 \times 10^{-8}$ relative difference), matching `MutualReachability(k=6)` against `fast-hdbscan(..., min_samples=5)`. Single-threaded (`1T`) and all-core (`MT`) runs execute in isolated subprocesses.

    Reproduce `benchmarks/results/mst.json`, rebuild tables/plots, or compare against the saved baseline:

    ```bash
    just bench-data mst                    # Regenerate mst.json
    just bench-docs mst                    # Regenerate mst.json and rebuild docs tables/figures
    just bench-tables                      # Rebuild docs tables/figures from existing JSON snapshots
    just baseline-compare --suite mst      # Compare against benchmarks/results/baseline.json
    ```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; rendered from `benchmarks/results/mst.json`.
[^scipy_mst]: `scipy.sparse.csgraph.minimum_spanning_tree` requires materializing a dense $n \times n$ pairwise distance matrix in Python first (~1.6 s at $n = 3{,}000$), so matrix-free `prim_mst` and `fast-hdbscan` are the meaningful spatial MST baselines.
[^jit]: `fast-hdbscan` incurs Numba LLVM compilation on first call, which is excluded by warm-up passes before timing.
[^wspd]: When a fair [SplitTree][spatial_trees.split_tree.SplitTree] and [Wspd][spatial_trees.wspd.Wspd] are already built for geometric spanners or closest pairs, `Wspd(s=2.5).mst(method="bcp")` extracts the exact MST directly (3.21 ms vs. 1.47 ms for `mst(KdTree)` from scratch at $n = 2{,}000$ in 2D).
