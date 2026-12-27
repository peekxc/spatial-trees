# Ordered & Interval Tree Benchmarks

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/benches/ordered_bench.rs" title="Rust module spatial_trees_core::{segment_tree,btree}"><span class="mt-badge-key">rust</span><span class="mt-badge-val">segment_tree·btree</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/segment-tree (40.3 KB gz)"><span class="mt-badge-key">wasm/segment-tree</span><span class="mt-badge-val">40.3 KB gz</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/btree (28.1 KB gz)"><span class="mt-badge-key">wasm/btree</span><span class="mt-badge-val">28.1 KB gz</span></a>
</p>

This page benchmarks the ordered and interval indices in `spatial-trees`—[SegmentTree][spatial_trees.segment_tree.SegmentTree], [IntervalTree][spatial_trees.segment_tree.IntervalTree], [BTree][spatial_trees.btree.BTree], and dynamic [SpatialBTree][spatial_trees.btree.SpatialBTree]—from $n = 5{,}000$ to $100{,}000$. Compiled-Rust vs. Python/NumPy comparisons are separated from compiled-Rust vs. Rust crate comparisons so language overhead is never confused with algorithmic scaling, and you can expand **Data table** beneath any plot for exact timings[^env].

```python exec="on" html="1" session="ord"
# markdown-exec: hide
import importlib

import docs._bench_charts as _bc
import docs._suite_views as _sv

importlib.reload(_bc)
importlib.reload(_sv)

from docs._suite_views import (
    render_ordered_1d_numpy,
    render_ordered_1d_pypi,
    render_ordered_box_2d,
    render_ordered_rust_crates,
)
```

## 1D ordered & interval queries

For 1D range folds, interval stabbing, and ordered key scans ($q = 1{,}000$ random queries, single-threaded), logarithmic trees avoid the $O(n)$ scan cost of NumPy slices and masks while keeping memory flat and cache-local compared to pure-Python object trees (`intervaltree` and `sortedcontainers`). For read-only 1D range counts on a static array, standard-library `bisect` remains competitive with dynamic `BTree`.

=== "vs. NumPy & `bisect`"

    ```python exec="on" html="1" session="ord"
    # markdown-exec: hide
    print(render_ordered_1d_numpy())
    ```

=== "vs. PyPI packages"

    ```python exec="on" html="1" session="ord"
    # markdown-exec: hide
    print(render_ordered_1d_pypi())
    ```

## Dynamic 2D box queries

When planar points arrive or leave dynamically, Morton-keyed `SpatialBTree` answers exact rectangular box queries while supporting live insertions and deletions. On 200 closed rectangles over uniform points in $[0, 100]^2$, it tracks static `QuadTree` and `KdTree` closely while avoiding linear NumPy mask scans.

```python exec="on" html="1" session="ord"
# markdown-exec: hide
print(render_ordered_box_2d())
```

## Pure-Rust crates

To compare compiled Rust directly against compiled Rust without Python overhead, the bars below measure build and query times on 20,000 uniform planar points and 500 rectangular box queries (`float64`, single-threaded). Note that `rstar`, `KdTree`, and `QuadTree` index continuous `float64` coordinates, whereas `quadtree_rs` indexes a discrete `u64` grid.

```python exec="on" html="1" session="ord"
# markdown-exec: hide
print(render_ordered_rust_crates())
```

??? info "Benchmark setup & reproduction"
    All query workloads verify exact output equivalence against reference scans before recording timings (`q = 1,000` for 1D queries, `200` rectangles for Python 2D box queries, `500` rectangles for Rust crate benchmarks).

    Reproduce `benchmarks/results/ordered.json`, rebuild tables/plots, or compare against the saved baseline:

    ```bash
    just bench-data ordered                    # Regenerate ordered.json
    just bench-docs ordered                    # Regenerate ordered.json and rebuild docs tables/figures
    just bench-tables                          # Rebuild docs tables/figures from existing JSON snapshots
    just baseline-compare --suite ordered      # Compare against benchmarks/results/baseline.json
    ```

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`; single-threaded execution rendered from `benchmarks/results/ordered.json`.
