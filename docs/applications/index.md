---
hide:
  - toc
---

# Applications

--8<-- "docs/_includes/attribution.html"

Each guide below pairs one recurring computational-geometry or machine-learning workflow with a complete, executable implementation built directly on `spatial-trees` primitives, accompanied by inline visual outputs and single-command reproducible scaling benchmarks (`just bench-data apps`).

<div class="grid cards" markdown>

- **[Force-Directed Graph Layout](force_directed.md)**

    Replace NetworkX's $O(n^2)$ repulsive force loop with planar Barnes–Hut summation (`QuadTree.barnes_hut`), achieving >100× single-threaded speedups at $n = 4{,}000$ in ~20 lines of NumPy.

- **[HDBSCAN, FOSC, & RSL](hdbscan.md)**

    Build Hartigan cluster trees and Chaudhuri–Dasgupta Robust Single Linkage hierarchies via `cluster_tree` / `rsl`, export SciPy-compatible dendrograms, and extract unsupervised or semi-supervised clusters via Campello et al.'s generic `fosc` and `hdbscan`.

- **[Kernel Density Estimation](kde.md)**

    Accelerate isotropic and Cholesky-whitened full-covariance 2D KDE across `Gaussian`, `Matern32`, `Laplace`, and `ScalarCauchy` kernels via `dual_kernel_sum`, with an interactive bandwidth and cross-section explorer.

- **[Mean-Shift Mode Seeking](mean_shift.md)**

    Follow gradient-flow integral curves to density modes and non-convex basins of attraction via `dual_kernel_sum` and `KdTree.query_radius`, featuring an interactive flow-time slider and benchmarks against `sklearn.cluster.MeanShift`.

- **[Geometric Network Spanners](geometric_spanners.md)**

    Construct ultra-sparse exact greedy $t$-spanners (`~1.4n` edges in 2D, sparser than Delaunay) in $O(n)$ memory with certified shortest-path stretch $\le t$ using `SplitTree`, `Wspd`, and `t_spanner`.

- **[Dynamic Spatial Culling & Coverage](spatial_coverage.md)**

    Stream live 2D entity updates and viewport box queries without rebuilding static trees using `SpatialBTree`, and measure exact deduplicated footprint area and perimeter via `union_area_2d` and `union_perimeter_2d`.

- **[Metric Coresets & Farthest-Point Sampling](coresets.md)**

    Extract nested 2-approximate $k$-center landmarks and $\varepsilon$-nets across arbitrary metrics via `greedy_permutation`, preserving rare modes that uniform subsampling misses.

</div>
