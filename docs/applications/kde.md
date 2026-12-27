# Kernel Density Estimation

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/dual_tree/fmm.rs" title="Rust modules spatial_trees_core::dual_tree::{fmm,barnes_hut} and spatial_trees_core::kdtree"><span class="mt-badge-key">rust</span><span class="mt-badge-val">fmm·barnes_hut·kdtree</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/kernels (44.5 KB gz) &amp; wasm/kdtree (46.6 KB gz)"><span class="mt-badge-key">wasm</span><span class="mt-badge-val">kernels·kdtree</span></a>
</p>

[Kernel density estimation](https://en.wikipedia.org/wiki/Kernel_density_estimation) (KDE)[^1][^2] reconstructs a smooth probability density $p(x)$ directly from observations $X = \{x_1, \dots, x_n\} \subset \mathbb{R}^d$ without forcing a parametric shape or suffering the discontinuities and bin-origin artifacts of a histogram. Instead of tallying points inside fixed boxes, KDE places a smooth radially symmetric kernel bump $K_h(x, x_j)$ of width $h > 0$ on every observation and averages them:

$$
\hat{p}_h(x) = \frac{1}{n h^d} \sum_{j=1}^{n} K\!\left(\frac{\lVert x - x_j \rVert_2}{h}\right).
$$

Evaluating $\hat{p}_h$ across $m$ grid locations or all $n$ sample points directly—as in `scipy.stats.gaussian_kde`—requires $O(mn)$ pairwise kernel evaluations. Evaluating the exact same sum via dual-tree Taylor FMM ([dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum]) or single-tree [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] reduces the post-build cost to $O(m + n)$ while keeping relative $L_2$ error below $10^{-2}$ (or $10^{-3}$ at tighter opening angle $\theta$).

## Bandwidth, kernels, and cross-sections

Two choices govern the shape of $\hat{p}_h$: the **bandwidth $h$**, which controls the bias–variance trade-off (small $h$ overfits individual samples; large $h$ merges nearby modes), and the **kernel profile $K$**, which governs local shape, support, and tail decay. Writing $u = r / h$, the five standard KDE kernels below cover both infinite-support profiles (accelerated via planar `QuadTree` FMM / Barnes–Hut) and compactly supported profiles ($u \le 1$, evaluated exactly in any dimension via [KdTree.radius_kernel_sum][spatial_trees.kdtree.KdTree.radius_kernel_sum]):

- [Gaussian][spatial_trees.quadtree.Gaussian] ($e^{-u^2 / 2}$) — infinitely smooth with super-exponential tail decay.
- Epanechnikov ($(1 - u^2)\,\mathbf{1}_{u \le 1}$) — parabolic compact profile minimizing asymptotic mean integrated squared error.
- Uniform ($\mathbf{1}_{u \le 1}$) — equal weight inside radius $h$ (also `"boxcar"` or `"flat"`).
- Triangular ($(1 - u)\,\mathbf{1}_{u \le 1}$) — piecewise-linear decay reaching zero at $r = h$.
- [Laplace][spatial_trees.quadtree.Laplace] ($e^{-u}$) — exponential decay with a sharp cusp at $r = 0$.

Scrub the continuous bandwidth slider $h \in [0.20, 3.00]$ below (computed **live in WebAssembly** via `wasm/kernels` and `wasm/kdtree`), switch between these five kernels, and **drag or click the horizontal dashed line** on the left 2D gradient surface to inspect the synchronized 1D cross-section $\hat{p}(x, y_0)$ on the right.

<div data-app-widget="kde"></div>

## Full-covariance KDE via Cholesky whitening

Real planar datasets rarely have equal variance along both axes. Given a symmetric positive-definite bandwidth covariance matrix $\Sigma = L L^\top$ (for example, Scott's rule $\Sigma = n^{-2/(d+4)} \widehat{\mathrm{Cov}}(X)$ used by `scipy.stats.gaussian_kde`), changing variables to whitened coordinates $z_j = L^{-1} x_j$ turns an arbitrary rotated, elliptical Gaussian kernel into the isotropic unit-bandwidth [Gaussian][spatial_trees.quadtree.Gaussian] kernel:

$$
\hat{p}_{\Sigma}(t)
= \frac{1}{n \, (2\pi)\lvert \det L \rvert} \sum_{j=1}^{n} \exp\!\left(-\frac{\lVert L^{-1}(t - x_j) \rVert_2^2}{2}\right)
= \frac{1}{n \, (2\pi)\lvert \det L \rvert} \sum_{j=1}^{n} K_1(z, z_j).
$$

Because $K_1(u, v) = \exp(-\lVert u - v \rVert_2^2 / 2)$ is radially symmetric, [kde][spatial_trees.kde.kde] whitens full-covariance bandwidth matrices (`"scott"`, `"silverman"`, or custom $\Sigma$) automatically and evaluates the resulting sum via [dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum] or [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] in $O(m + n)$ time.

```python exec="on" source="material-block" session="kde-code"
import numpy as np
from spatial_trees import data, kde

pts = data.gaussian_modes(400, std=0.72, seed=11)

est = kde(pts, bandwidth="scott", kernel="gaussian", order=1, theta=0.35)
exact = kde(pts, bandwidth="scott", kernel="gaussian", method="exact")
print(
    f"FMM order=1 rel L2 error vs exact: {np.linalg.norm(est - exact) / np.linalg.norm(exact):.2e}"
)
```

## Scaling vs. `scipy.stats.gaussian_kde` & `sklearn.neighbors.KernelDensity`

The comparison below times all-points full-covariance 2D KDE on four-mode planar mixtures (`float64`, single-threaded) across `dual_kernel_sum` (orders 0 and 1), `QuadTree.barnes_hut` (order 2), `scipy.stats.gaussian_kde`, and `sklearn.neighbors.KernelDensity(rtol=1e-2)`[^env].

```python exec="on" html="1" session="kde-bench"
# markdown-exec: hide
import importlib
import docs._bench_charts as _bc

importlib.reload(_bc)
from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

k_rows = load_results("applications")["kde"]
ns = [r["n"] for r in k_rows]
cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in ns]
t_rows = [
    {"group": "spatial-trees (1T, θ = 0.35)"},
    {
        "label": "dual_kernel_sum (order=0)",
        "lib_key": "fmm_order0",
        "values": {f"n{r['n']}": r["fmm0_ms"] for r in k_rows},
        "subs": {f"n{r['n']}": f"e={r['fmm0_err']:.1e}" for r in k_rows},
    },
    {
        "label": "dual_kernel_sum (order=1)",
        "lib_key": "fmm_order1",
        "values": {f"n{r['n']}": r["fmm1_ms"] for r in k_rows},
        "subs": {f"n{r['n']}": f"e={r['fmm1_err']:.1e}" for r in k_rows},
    },
    {
        "label": "QuadTree.barnes_hut (order=2)",
        "lib_key": "bh_order2",
        "values": {f"n{r['n']}": r["bh2_ms"] for r in k_rows},
        "subs": {f"n{r['n']}": f"e={r['bh2_err']:.1e}" for r in k_rows},
    },
    {"group": "Reference baselines (1T)"},
    {
        "label": "scipy.stats.gaussian_kde",
        "lib_key": "scipy_kde",
        "values": {f"n{r['n']}": r["scipy_kde_ms"] for r in k_rows},
    },
    {
        "label": "sklearn.KernelDensity",
        "lib_key": "sklearn_kde",
        "pill": "rtol=1e-2",
        "values": {f"n{r['n']}": r["sklearn_kde_ms"] for r in k_rows},
        "subs": {f"n{r['n']}": f"e={r['sklearn_kde_err']:.1e}" for r in k_rows},
    },
]
print(
    render_heat_table(
        row_header="Solver",
        columns=cols,
        rows=t_rows,
        orient="cols",
        col_unit="ms · rel L₂",
        ref_row_idx=3,
        ref_label="scipy.stats.gaussian_kde",
        unit="ms (all-points 2D KDE, 1T)",
        footnote="Muted tag = relative L₂ error vs. exact scipy.stats.gaussian_kde.",
    )
)
print(
    render_scaling_chart(
        "2D All-Points KDE — spatial-trees vs. SciPy & scikit-learn (1T)",
        [f"n={v:,}" for v in ns],
        [
            ("fmm_order0", [r["fmm0_ms"] for r in k_rows]),
            ("fmm_order1", [r["fmm1_ms"] for r in k_rows]),
            ("bh_order2", [r["bh2_ms"] for r in k_rows]),
            ("scipy_kde", [r["scipy_kde_ms"] for r in k_rows]),
            ("sklearn_kde", [r["sklearn_kde_ms"] for r in k_rows]),
        ],
        x_title="Number of planar points n",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=210,
    )
)
```

At $n = 16{,}000$, `QuadTree.barnes_hut(order=2)` evaluates all 16,000 densities in **40.0 ms** (`dual_kernel_sum(order=1)` in **42.7 ms**, relative $L_2$ error $6.3 \times 10^{-3}$) versus **591.1 ms** in `scipy.stats.gaussian_kde` (**14.8× faster**) and **1.12 s** in `sklearn.neighbors.KernelDensity(rtol=1e-2)` (**27.9× faster**).

## Extensions built on the same kernel-sum primitives

=== "Nadaraya–Watson kernel regression"

    [nadaraya_watson][spatial_trees.kde.nadaraya_watson] evaluates the kernel smoother $\hat{f}(t) = \frac{\sum_j K_h(t, x_j)\, y_j}{\sum_j K_h(t, x_j)}$ in two FMM passes, safely handling signed responses.

    ```python exec="on" source="material-block" session="kde-code"
    from spatial_trees import nadaraya_watson

    y_val = np.sin(pts[:, 0]) + np.cos(pts[:, 1])
    y_hat = nadaraya_watson(pts, y_val, bandwidth=0.8)
    print(f"Nadaraya-Watson RMSE: {np.sqrt(np.mean((y_hat - y_val) ** 2)):.3f}")
    ```

=== "Heavy-tailed & rough kernels"

    Swap `"gaussian"` for `"laplace"`, `"matern32"`, or `"cauchy"` directly in [kde][spatial_trees.kde.kde].

    ```python exec="on" source="material-block" session="kde-code"
    for name in ("laplace", "matern32", "cauchy"):
        vals = kde(pts, bandwidth=1.0, kernel=name)
        print(f"{name:10s} mean density={vals.mean():.4f}")
    ```

=== "Compact kernels (any $d$)"

    For arbitrary ambient dimension $d \ge 1$, seven compactly supported kernels—`"uniform"` (`"boxcar"` / `"flat"`), `"triangular"`, `"epanechnikov"`, `"biweight"` (`"quartic"`), `"triweight"`, `"tricube"`, and `"cosine"`—dispatch directly to exact [KdTree.radius_kernel_sum][spatial_trees.kdtree.KdTree.radius_kernel_sum] with analytic $d$-dimensional normalization.

    ```python exec="on" source="material-block" session="kde-code"
    pts_5d = np.random.default_rng(11).normal(0.0, 1.0, size=(500, 5))
    for name in ("uniform", "epanechnikov", "biweight", "tricube", "cosine"):
        dens = kde(pts_5d, bandwidth=1.8, kernel=name)
        print(f"5D {name:12s} mean density={dens.mean():.5f}")
    ```

## Practical caveats

- Both [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] and [dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum] target planar ($\mathbb{R}^2$) smooth kernel sums; for $d \ge 3$, compactly supported kernels dispatch automatically to exact [KdTree.radius_kernel_sum][spatial_trees.kdtree.KdTree.radius_kernel_sum], while infinite-support smooth kernels evaluate exact dense sums (or use `scipy.stats.gaussian_kde` / `sklearn.neighbors.KernelDensity`).
- When evaluating a few query points against a large reference sample ($m \ll n$), single-tree `qt_src.barnes_hut(targets, order=2)` avoids building a query tree and outperforms dual-tree `dual_kernel_sum`.
- Tightening the opening criterion $\theta$ from `0.5` to `0.35` trades roughly $1.5\times$ runtime for an order-of-magnitude drop in relative $L_2$ error.

[^1]: Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman & Hall.
[^2]: Scott, D. W. (1992). *Multivariate Density Estimation: Theory, Practice, and Visualization*. Wiley.
[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, SciPy, scikit-learn, Rust `--release`, single-threaded `float64` (`just bench-data apps --only kde`).
