# Kernel Sums (Barnes-Hut) Benchmarks

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/benches/quadtree_bench.rs" title="Rust module spatial_trees_core::dual_tree::{barnes_hut,fmm}"><span class="mt-badge-key">rust</span><span class="mt-badge-val">barnes_hut·fmm</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/kernels (36.5 KB gz)"><span class="mt-badge-key">wasm/kernels</span><span class="mt-badge-val">36.5 KB gz</span></a>
</p>

This page benchmarks planar $O(n \log n)$ kernel summation in [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] using centroid (`order=0`) and quadratic (`order=2`) Taylor summaries—see [Kernel Sums](../algorithms/kernel_sums.md#cell-summaries-and-taylor-expansion) for why the linear moment vanishes about the weighted centroid. Because Barnes-Hut is an approximate method, you can expand **Data table** beneath any chart to inspect verified relative $L_2$ errors alongside exact runtimes[^env].

```python exec="on" html="1" session="ker"
# markdown-exec: hide
import importlib

import docs._bench_charts as _bc
import docs._suite_views as _sv

importlib.reload(_bc)
importlib.reload(_sv)

from docs._suite_views import (
    render_kernel_accuracy_tradeoff,
    render_kernel_pykeops_crossover,
    render_kernel_scaling_direct,
)
```

## Scaling & accuracy vs. exact summation

On clustered planar point clouds (`InverseSquare(eps=1e-2)`), quadratic Taylor summaries add modest runtime over centroid summaries while cutting relative $L_2$ error by roughly an order of magnitude. Use the tabs below to compare scaling against direct $O(n^2)$ summation at $\theta = 0.5$ and inspect how error drops as the opening angle tightens from $\theta = 0.8$ to $0.3$.

=== "Scaling ($\theta = 0.5$)"

    ```python exec="on" html="1" session="ker"
    # markdown-exec: hide
    print(render_kernel_scaling_direct())
    ```

=== "Accuracy vs. opening angle $\theta$"

    ```python exec="on" html="1" session="ker"
    # markdown-exec: hide
    print(render_kernel_accuracy_tradeoff())
    ```

## Approximate Barnes-Hut vs. exact `PyKeOps` CPU

Comparing Barnes-Hut against `PyKeOps` on CPU is not an exactness race: `PyKeOps` evaluates every pair to machine precision through a JIT-compiled C++ reduction[^jit] (and accelerates further on GPUs), whereas `QuadTree.barnes_hut` trades roughly $10^{-4}$ relative $L_2$ error for $O(n \log n)$ CPU scaling with zero runtime compiler. The curve below shows where that trade-off pays off on CPU, with all four tested kernels (`Gaussian`, `Laplace`, `ScalarCauchy`, `Matern32`) in the data table.

```python exec="on" html="1" session="ker"
# markdown-exec: hide
print(render_kernel_pykeops_crossover())
```

??? info "Benchmark setup & reproduction"
    All runs evaluate single-threaded `float64` planar sums on 12-cluster Gaussian clouds, reporting verified relative $L_2$ error against exact $O(n^2)$ summation.

    Reproduce `benchmarks/results/kernel_sums.json`, rebuild tables/plots, or compare against the saved baseline:

    ```bash
    just bench-data kernels                    # Regenerate kernel_sums.json
    just bench-docs kernels                    # Regenerate kernel_sums.json and rebuild docs tables/figures
    just bench-tables                          # Rebuild docs tables/figures from existing JSON snapshots
    just baseline-compare --suite kernels      # Compare against benchmarks/results/baseline.json
    ```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded CPU execution rendered from `benchmarks/results/kernel_sums.json`.
[^jit]: `PyKeOps` compiles a C++ kernel on first call for each formula signature, excluded by warm-up passes; OpenMP flags are stripped on Apple Clang where `libomp` is absent.
