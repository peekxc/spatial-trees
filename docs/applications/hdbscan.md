# HDBSCAN, FOSC, & Robust Single Linkage

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/dual_tree/mst.rs" title="Rust module spatial_trees_core::dual_tree::mst"><span class="mt-badge-key">rust</span><span class="mt-badge-val">dual_tree::mst</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/mst (68.3 KB gz)"><span class="mt-badge-key">wasm/mst</span><span class="mt-badge-val">68.3 KB gz</span></a>
</p>

Density-based [hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering) defines clusters directly from the topography of an underlying probability density rather than assuming convex or spherical shapes. In `spatial-trees`, Dual-Tree Borůvka ([mst][spatial_trees.mst.mst]) computes the exact mutual-reachability spanning tree in subquadratic time and $O(n)$ memory, while [spatial_trees.cluster][spatial_trees.cluster] encapsulates Hartigan's cluster tree, Chaudhuri–Dasgupta Robust Single Linkage, SciPy-compatible dendrogram export, and Campello et al.'s generic **FOSC** extraction framework (of which **HDBSCAN** is one specialization).

## High-density clusters and cluster trees

Let $p : \mathcal{X} \to [0, \infty)$ be a continuous probability density on a connected domain $\mathcal{X} \subseteq \mathbb{R}^d$. Following Hartigan[^1], for any density level $\lambda \ge 0$ the **upper level set** is

$$
\mathcal{L}_p(\lambda) = \{\, x \in \mathcal{X} : p(x) \ge \lambda \,\}.
$$

Its maximal path-connected components are called **high-density clusters** at level $\lambda$. Because $\lambda_1 \le \lambda_2$ implies $\mathcal{L}_p(\lambda_2) \subseteq \mathcal{L}_p(\lambda_1)$, any two high-density clusters are either disjoint or nested one inside the other[^lam]. Collecting all high-density clusters across $\lambda \ge 0$ therefore yields a rooted hierarchy—the **cluster tree** $\mathcal{T}(p)$[^1].

For any two disjoint high-density clusters $A, A' \in \mathcal{T}(p)$, the density level at which they merge is the minimax pass height across all continuous paths connecting them:

$$
\lambda^*(A, A') = \sup_{\gamma : A \leadsto A'} \; \inf_{t \in [0, 1]} p\bigl(\gamma(t)\bigr).
$$

For every $\lambda > \lambda^*(A, A')$, $A$ and $A'$ lie in separate components of $\mathcal{L}_p(\lambda)$; as $\lambda$ drops below $\lambda^*(A, A')$, those two components merge into one[^morse].

The figure below illustrates this correspondence on a 1D three-mode density $p(x)$ generated directly via [density_cluster_tree][spatial_trees.cluster.density_cluster_tree]: slicing at $\lambda_0$ yields three disjoint high-density clusters $A_1, A_2, A_3$, whose branches in $\mathcal{T}(p)$ merge at the exact saddle heights $\lambda_1^*$ and $\lambda_2^*$ aligned horizontally with the valleys of $p$.

```python exec="on" html="1" session="hdb-intro"
# markdown-exec: hide
import numpy as np
from spatial_trees import density_cluster_tree, to_svg

x = np.linspace(-4.8, 5.0, 500)
p = (
    0.38 * np.exp(-0.5 * ((x + 2.4) / 0.68) ** 2) / (np.sqrt(2.0 * np.pi) * 0.68)
    + 0.34 * np.exp(-0.5 * ((x - 0.35) / 0.56) ** 2) / (np.sqrt(2.0 * np.pi) * 0.56)
    + 0.28 * np.exp(-0.5 * ((x - 2.35) / 0.58) ** 2) / (np.sqrt(2.0 * np.pi) * 0.58)
)
dct = density_cluster_tree(x, p, slice_level=0.145)
print(to_svg(dct, width=680, height=265))
```

## Robust Single Linkage and mutual reachability

Classical single linkage estimates $\mathcal{T}(p)$ by connecting points within distance $r$, which corresponds to the minimum spanning tree of $(X, d)$. In $d \ge 2$, however, sparse points in the valley around $\lambda^*(A, A')$ can bridge distinct clusters too early (*chaining*).

Chaudhuri and Dasgupta[^2] resolved chaining with **Robust Single Linkage (RSL)** by inflating distances in sparse regions. Let $c_k(x)$ denote the distance from $x \in X$ to its $k$-th nearest neighbor (a local inverse-density estimate). For a scaling parameter $\alpha \in (0, 1]$, the **mutual-reachability distance** is

$$
d_{\text{mreach}, k, \alpha}(x, y) = \max\!\bigl\{c_k(x),\, c_k(y),\, \alpha\, d(x, y)\bigr\}.
$$

Points inside dense cores keep their natural spacing, while sparse valley and noise points are pushed out to radius $c_k(x)$ before they can bridge distinct clusters. The exact minimum spanning tree $T^*$ of $(X, d_{\text{mreach}, k, \alpha})$ yields the full Robust Single Linkage cluster tree (setting $\alpha = 1$ gives the HDBSCAN hierarchy).

## Condensed trees, FOSC, and HDBSCAN

A single horizontal cut of the cluster tree at radius $r$ cannot separate a tight high-density cluster and a wider low-density cluster at the same time. **FOSC** (*Framework for Optimal Selection of Clusters*, Campello, Moulavi, Zimek, & Sander[^3]) extracts a flat partition across *different* density levels in two steps:

1. **Condense the tree**: Walk top-down from the root; whenever a branch splits into one large group and a fragment smaller than $m_{\min}$, treat the small fragment as points falling out of the parent cluster rather than a genuine split. The surviving splits form the **condensed tree** $\mathcal{T}_c$, where every node $C \in \mathcal{T}_c$ records its birth scale $\lambda_{\text{birth}}(C) = 1 / w_{\text{birth}}$ and the scale $\lambda_p(x) = 1 / w_x$ at which each member point leaves $C$.
2. **Select an optimal flat clustering**: A valid flat selection $\mathcal{S} \subseteq \mathcal{T}_c$ chooses *at most one cluster along any path from the root to a leaf* (a tree antichain), so selected clusters are pairwise disjoint. Given any additive cluster-quality score $J(C)$, the optimal selection is found in one bottom-up pass:

$$
\max_{\mathcal{S}} \sum_{C \in \mathcal{S}} J(C),
\qquad
\hat{S}(C) = \max\!\Bigl\{\, J(C),\; \sum_{C' \in \mathrm{children}(C)} \hat{S}(C') \,\Bigr\}.
$$

Two standard choices of $J(C)$ correspond to the extraction modes below:

- **HDBSCAN (Excess of Mass / Maximum Stability)**[^4] scores each cluster by its total persistence across inverse distance $\lambda = 1 / w$:

$$
J_{\text{EoM}}(C) = \sum_{x \in C} \bigl(\lambda_p(x) - \lambda_{\text{birth}}(C)\bigr).
$$

- **Leaf Clusters** selects every leaf of the condensed tree to obtain the finest coherent sub-clusters:

$$
J_{\text{leaf}}(C) = \begin{cases} 1 & \text{if } C \text{ has no children in } \mathcal{T}_c, \\ 0 & \text{otherwise.} \end{cases}
$$

- **Semi-supervised FOSC**[^3] augments $\hat{S}(C)$ with pairwise must-link and cannot-link constraint satisfaction before breaking ties by $J(C)$.

## Interactive cluster tree and FOSC explorer

Everything below runs **live in WebAssembly** (`wasm/mst`). Switch across six planar datasets—including variable-density mixtures and complex non-convex benchmarks (`Clusterable Shapes` and `Chameleon DS3`)—adjust **$k \in [1, 24]$**, compare **HDBSCAN (Max Stability)**, **Leaf Clusters**, and **RSL Horizontal Cut**, and toggle the right panel between the **Condensed Tree** (ribbon width proportional to cluster size, selected clusters circled) and the full **Dendrogram**.

<div data-app-widget="cluster-tree"></div>

## Consistency, merge distortion, pruning, and persistence

Making statistical convergence precise for density-based hierarchical clustering brings together four complementary ideas:

### 1. Hartigan consistency vs. continuum percolation

Let $X_n = \{x_1, \dots, x_n\}$ be an i.i.d. sample from $p$, and let $\mathcal{T}_n$ be an empirical cluster tree over $X_n$. For any subset $A \subseteq \mathcal{X}$, write $A_n \in \mathcal{T}_n$ for the **smallest empirical cluster** in $\mathcal{T}_n$ containing $A \cap X_n$ (equivalently, the lowest common ancestor $\mathrm{LCA}(A \cap X_n)$). Following Hartigan[^1], $\mathcal{T}_n$ is **Hartigan-consistent** if, for every pair of disjoint high-density clusters $A, A'$ of $\mathcal{L}_p(\lambda)$,

$$
\mathbb{P}\bigl(A_n \cap A'_n = \emptyset\bigr) \;\longrightarrow\; 1 \qquad \text{as } n \to \infty.
$$

- **In $d = 1$, single linkage ($k = 1$) is Hartigan-consistent**[^1]: MST edges along the line are adjacent order-statistic gaps, and the widest interior gap between $A$ and $A'$ falls near the valley minimum where $p$ attains $\lambda^*(A, A')$.
- **In $d \ge 2$, single linkage is not Hartigan-consistent**[^1]: via a reduction to continuum percolation, single linkage achieves only **fractional consistency**—requiring the density contrast $\inf_{A \cup A'} p / \lambda^*(A, A')$ to exceed a dimension-dependent percolation constant $c_d > 1$, and guaranteeing only disjoint empirical clusters capturing *positive fractions* of $A \cap X_n$ and $A' \cap X_n$.

### 2. Beyond Hartigan consistency: the merge distortion metric

Eldridge, Belkin, and Wang[^ebw] showed that Hartigan consistency alone is too weak to characterize tree convergence: it permits **over-segmentation** (fragmenting one connected cluster into spurious sub-clusters) and **improper nesting**, and it does not constrain the *heights* at which clusters merge.

To compare two cluster trees quantitatively, define the **merge height** $m_{\mathcal{T}}(x, x')$ of two points $x, x'$ as the height of the lowest cluster in $\mathcal{T}$ containing both (for the true density tree $\mathcal{T}(p)$, $m_p(x, x')$ is the minimax pass height $\lambda^*(x, x')$). The **merge distortion metric**[^ebw] measures the worst-case discrepancy between pairwise merge heights:

$$
d_M(\mathcal{T}_1, \mathcal{T}_2) = \sup_{x, x'} \bigl|\, m_{\mathcal{T}_1}(x, x') - m_{\mathcal{T}_2}(x, x') \,\bigr|.
$$

Convergence in $d_M$ is equivalent to two stronger limit properties that jointly imply Hartigan consistency:

- **Uniform separation** — distinct high-density clusters merging at level $\lambda^*$ remain separate in $\mathcal{T}_n$ at every level $\lambda^* + \delta$ for large $n$.
- **Uniform minimality** — points in the same component of $\mathcal{L}_p(\lambda)$ are already connected in $\mathcal{T}_n$ at level $\lambda - \delta$, ruling out over-segmentation.

When edge weights $w$ of the mutual-reachability tree are mapped to the empirical $k$-NN density scale

$$
\hat{p}_k(w) = \frac{k - 1}{n\, v_d\, w^d}, \qquad v_d = \frac{\pi^{d/2}}{\Gamma(d/2 + 1)},
$$

Eldridge, Belkin, and Wang[^ebw] prove that **Robust Single Linkage** converges to $\mathcal{T}(p)$ in the merge distortion metric ($d_M(\widehat{\mathcal{T}}_n, \mathcal{T}(p)) \xrightarrow{p} 0$) whenever $k(n) / \log n \to \infty$ and $k(n) / n \to 0$. In contrast, 1D single linkage ($k = 1$) is Hartigan-consistent yet *inconsistent* in merge height because single order-statistic gaps fluctuate by a $\log n$ factor. Both [merge_heights][spatial_trees.cluster.merge_heights] and [merge_distortion][spatial_trees.cluster.merge_distortion] expose this metric directly in Python.

### 3. Finite-sample $(\sigma, \epsilon)$-separation and consistent pruning

To establish finite-sample rates without parametric assumptions, Chaudhuri & Dasgupta[^2] and Chaudhuri, Dasgupta, Kpotufe, & von Luxburg[^5] define **$(\sigma, \epsilon)$-separation**: two sets $A, A' \subset \mathcal{X}$ are $(\sigma, \epsilon)$-separated if there exists a separator set $S \subset \mathcal{X}$ intersecting every continuous path from $A$ to $A'$ whose $\sigma$-neighborhood $S^\sigma = S + B(0, \sigma)$ satisfies

$$
\sup_{x \in S^\sigma} p(x) \;<\; (1 - \epsilon)\, \inf_{x \in A^\sigma \cup (A')^\sigma} p(x).
$$

With $k(n) \asymp \frac{d}{\epsilon^2} \log n$ ($k(n)/n \to 0$), **Robust Single Linkage** separates every $(\sigma, \epsilon)$-separated pair in any dimension $d \ge 1$[^2][^5].

To eliminate spurious finite-sample bumps without erasing small high-density modes, Kpotufe & von Luxburg[^kvl] and Chaudhuri et al.[^5] introduce a **density-contrast reconnection pruning** rule (implemented in [ClusterHierarchy.prune][spatial_trees.cluster.ClusterHierarchy.prune]). Rather than dropping clusters by point count (`min_cluster_size`), a branch $C$ merging at radius $w$ (density $\hat{\lambda}$) is reconnected into its sibling whenever its peak fails to clear the merge level by a chosen contrast threshold:

$$
w \le \tilde{\alpha}\, r_{\min}(C) \qquad \text{or} \qquad \hat{\lambda}_{\max}(C) - \hat{\lambda}(w) \le \tilde{\epsilon}.
$$

This size-independent rule preserves compact high-density peaks containing very few points while collapsing wide, shallow sampling fluctuations inside larger clouds:

```python exec="on" source="material-block" session="hdb-prune"
import numpy as np
from spatial_trees import fosc, leaf_objective, rsl

rng = np.random.default_rng(42)
# Two 70-point clouds plus one compact 9-point high-density peak
pts = np.vstack(
    [
        rng.normal([-3.0, 0.0], 0.55, (70, 2)),
        rng.normal([3.0, 0.0], 0.55, (70, 2)),
        rng.normal([0.0, 2.8], 0.12, (9, 2)),
    ]
)
hier = rsl(pts, k=7)

by_size = fosc(hier.condense(min_cluster_size=15))
by_contrast = fosc(hier.prune(scale_ratio=2.0), objective=leaf_objective)
print(f"condense(min_cluster_size=15): {by_size.n_clusters} clusters (misses 9-pt peak)")
print(f"prune(scale_ratio=2.0):        {by_contrast.n_clusters} clusters (keeps all 3 modes)")
```

```python exec="on" html="1" session="hdb-prune"
# markdown-exec: hide
from spatial_trees import to_svg

print(to_svg(by_contrast, width=680, height=255))
```

### 4. Generalizing via multiparameter persistence (degree-Rips)

Rolle and Scoccola[^6] unify these hierarchies inside a **2-parameter persistent clustering** object—the **degree-Rips bifiltration** $\mathcal{D}(X)_{r, k}$ indexed jointly by spatial scale $r \ge 0$ and neighbor count $k \ge 1$. At parameter pair $(r, k)$, $\mathcal{D}(X)_{r, k}$ retains every point with at least $k$ neighbors within distance $r$ and connects retained pairs within distance $r$ (the DBSCAN\* graph at $(r, k)$). Classical hierarchies are 1-parameter slices through this $(r, k)$ plane:

- **Single linkage** fixes $k = 1$ and sweeps $r \ge 0$.
- **RSL / HDBSCAN** takes a **horizontal slice** (fixed $k$, sweeping $r \ge 0$ via $d_{\text{mreach}, k}$).
- **Fixed-bandwidth level-set trees** take a **vertical slice** (fixed $r$, sweeping $k$).

Rolle and Scoccola[^6] prove that horizontal and vertical slices—including HDBSCAN—can be discontinuous under small perturbations in the Gromov–Prokhorov distance, whereas the full 2-parameter degree-Rips object and **non-horizontal monotone slices** coupling $(r, k)$ achieve *both* stability (in the correspondence-interleaving distance) and consistency for $\mathcal{T}(p)$.

### Live WebAssembly sampling convergence ($n \to 1{,}536$)

Press **Play** or scrub $n \in [32, 1{,}536]$ (computed live on every frame in `wasm/mst`) to watch **RSL ($k \propto \sqrt{n}$)** versus **Single Linkage ($k = 1$)** on known bimodal densities in **2D** and **1D**:

- **Ground-truth colors (left & right)**: **blue** marks the true high-density cluster $A$ and **red** marks $A'$ inside the known upper level set $\mathcal{L}_p(\lambda_0) = A \sqcup A'$; **gray** marks valley and tail samples with $p(x) < \lambda_0$.
- **Density-aligned cluster tree (right)**: merge heights are plotted upward on the empirical $k$-NN density scale $\hat{p}_k(w)$, with the steady **amber dashed line** marking the true saddle height $\lambda^* = p(x^*)$ and the bottom brackets marking $A_n = \mathrm{LCA}(A \cap X_n)$ and $A'_n = \mathrm{LCA}(A' \cap X_n)$. Disjoint brackets confirm Hartigan separation ($A_n \cap A'_n = \emptyset$); overlapping brackets reveal chaining.
- **Convergence strip (bottom)**: tracks the empirical merge height $\hat{\lambda}_n(A, A')$ against $\lambda^*$ and the saddle height error $|\hat{\lambda}_n(A, A') - \lambda^*|$ across $n$ (green dots = disjoint $A_n, A'_n$; red dots = chained). Notice how RSL converges onto $\lambda^*$ in both 1D and 2D, whereas single linkage fails merge-height convergence in 1D and chains in 2D.

<div data-app-widget="rsl-convergence"></div>

## Using the clustering API

All hierarchy construction, condensation, dendrogram export, and FOSC dynamic programming live in [spatial_trees.cluster][spatial_trees.cluster], so workflows stay concise and readable.

```python exec="on" source="material-block" session="hdb"
import numpy as np
from spatial_trees import cluster_tree, data, fosc, hdbscan, rsl

pts = data.multi_density_blobs(200, seed=14)

# 1. HDBSCAN (excess-of-mass FOSC specialization)
res = hdbscan(pts, min_cluster_size=15, min_samples=6)
print(f"HDBSCAN: {res.n_clusters} clusters, {int(np.count_nonzero(res.labels == -1))} noise")

# 2. Robust Single Linkage cluster tree & level-set cut
hier = rsl(pts, k=6, alpha=0.85)
rsl_labels = hier.cut(threshold=0.32, min_cluster_size=10)
print(f"RSL (r=0.32): {int(rsl_labels.max() + 1)} clusters, linkage={hier.to_linkage().shape}")
```

Because `fosc` accepts *any* additive objective $J(C)$ and optional pairwise constraints on a [CondensedTree][spatial_trees.cluster.CondensedTree], custom unsupervised criteria and semi-supervised extraction take one call.

=== "Custom & semi-supervised FOSC"

    ```python exec="on" source="material-block" session="hdb"
    condensed = cluster_tree(pts, k=6).condense(min_cluster_size=12)

    # Custom additive objective (favor dense high-birth clusters)
    custom = fosc(condensed, objective=lambda c, _t: float(c.size) * c.birth_lambda)

    # Semi-supervised FOSC enforcing must-link / cannot-link constraints
    semi = fosc(condensed, must_link=[(0, 5)], cannot_link=[(0, 150)])
    print(f"custom FOSC={custom.n_clusters} clusters, semi-supervised={semi.n_clusters} clusters")
    ```

=== "Dendrogram & condensed tree export"

    `hierarchy.to_linkage()` returns a standard `(n - 1, 4)` matrix compatible with `scipy.cluster.hierarchy.dendrogram`, while `to_svg(res)` renders the clustered points alongside the tapered HDBSCAN **condensed tree** with selected clusters circled (zero external plotting dependencies).

    ```python exec="on" source="material-block" session="hdb"
    from spatial_trees import to_svg

    linkage = hier.to_linkage()  # SciPy-compatible [left, right, dist, size]
    clayout = res.condensed.to_layout()
    print(
        f"linkage={linkage.shape}, condensed_nodes={len(res.condensed.nodes)}, "
        f"max_lambda={clayout.max_lambda:.2f}, svg_ok={'<svg' in to_svg(res)}"
    )
    ```

    ```python exec="on" html="1" session="hdb"
    # markdown-exec: hide
    print(to_svg(res, width=680, height=270))
    ```

=== "Non-Euclidean metrics"

    Pass any metric supported by [CoverTree][spatial_trees.covertree.CoverTree]—such as geodesic `haversine` on $S^2$ or `jensen_shannon` on probability simplices—directly to `hdbscan` or `rsl`.

    ```python exec="on" source="material-block" session="hdb"
    rng = np.random.default_rng(7)
    geo = np.radians(
        np.vstack([rng.normal([42.3, -71.1], 0.4, (35, 2)), rng.normal([51.5, -0.1], 0.5, (35, 2))])
    )
    geo_res = hdbscan(geo, min_cluster_size=10, min_samples=5, metric="haversine")
    print(f"haversine HDBSCAN: {geo_res.n_clusters} clusters")
    ```

## Scaling vs. `sklearn.cluster.HDBSCAN` & dense SciPy

Because Dual-Tree Borůvka prunes subtree pairs without constructing a pairwise matrix, runtime stays near-linear in 2D. The comparison below times the mutual-reachability MST and full HDBSCAN pipeline against `sklearn.cluster.HDBSCAN(algorithm="kd_tree")` and a dense `scipy.spatial.distance.pdist` + `minimum_spanning_tree` baseline on eight-cluster Gaussian clouds with 10% uniform noise (`k = 6`, `min_cluster_size = 15`, single-threaded `float64`)[^env].

```python exec="on" html="1" session="hdb-bench"
# markdown-exec: hide
import importlib
import docs._bench_charts as _bc

importlib.reload(_bc)
from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

rows_raw = load_results("applications")["hdbscan"]
ns = [r["n"] for r in rows_raw]
cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in ns]

rows = [
    {"group": "spatial-trees (1T, f64)"},
    {
        "label": "MR-MST only (mst)",
        "lib_key": "st_mst_mr",
        "values": {f"n{r['n']}": r["st_mst_ms"] for r in rows_raw},
        "exclude_best": {f"n{v}" for v in ns},
    },
    {
        "label": "Full HDBSCAN (MST + FOSC EOM)",
        "lib_key": "st_hdbscan",
        "values": {f"n{r['n']}": r["st_full_ms"] for r in rows_raw},
        "tips": {
            f"n{r['n']}": (
                f"{r['st_full_ms']:.2f} ms ({r['sklearn_ms'] / r['st_full_ms']:.1f}× vs. sklearn)"
            )
            for r in rows_raw
        },
    },
    {"group": "External baselines (1T)"},
    {
        "label": "sklearn.cluster.HDBSCAN",
        "lib_key": "sklearn_hdbscan",
        "pill": "kd_tree",
        "values": {f"n{r['n']}": r["sklearn_ms"] for r in rows_raw},
    },
    {
        "label": "SciPy dense pdist + MST",
        "lib_key": "scipy_dense_mst",
        "values": {f"n{r['n']}": r["scipy_dense_ms"] for r in rows_raw},
    },
]
print(
    render_heat_table(
        row_header="Solver",
        columns=cols,
        rows=rows,
        orient="cols",
        col_unit="ms",
        ref_row_idx=2,
        ref_label="sklearn.cluster.HDBSCAN",
        unit="ms (k=6, min_cluster_size=15, 1T)",
        footnote="8-cluster 2D Gaussian mixture + 10% uniform noise; exact MST weights verified.",
    )
)
print(
    render_scaling_chart(
        "HDBSCAN & Mutual-Reachability MST Scaling (2D, k=6, 1T)",
        [f"n={v:,}" for v in ns],
        [
            ("st_mst_mr", [r["st_mst_ms"] for r in rows_raw]),
            ("st_hdbscan", [r["st_full_ms"] for r in rows_raw]),
            ("sklearn_hdbscan", [r["sklearn_ms"] for r in rows_raw]),
            ("scipy_dense_mst", [r["scipy_dense_ms"] for r in rows_raw]),
        ],
        x_title="Number of points n",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=205,
    )
)
```

At $n = 8{,}000$, the full `spatial-trees` pipeline completes in **21.7 ms** (12.4 ms in Rust Dual-Tree Borůvka plus 9.3 ms in condensation/FOSC) versus **89.9 ms** in `sklearn.cluster.HDBSCAN` (**4.1×** faster), while avoiding the $O(n^2)$ memory wall that pushes dense SciPy past **2.0 s** by $n = 4{,}000$.

## Practical caveats

- Dual-Tree Borůvka relies on low ambient or intrinsic dimension to prune subtree pairs; on isotropic Euclidean clouds above $d \approx 14$, flat matrix-free [prim_mst][spatial_trees.mst.prim_mst] overtakes tree solvers.
- Choosing `min_cluster_size` controls the granularity of the condensed tree independently of the density-smoothing neighbor count `min_samples` (`k`).
- Enabling `--features parallel` accelerates the mutual-reachability MST further across all CPU cores; see [Spanning Trees (MST) Benchmarks](../benchmarks/mst.md) for 1T and MT comparisons against `fast-hdbscan`.

[^lam]: Formally, a collection of subsets where every pair is either disjoint or nested is called a [laminar family](https://en.wikipedia.org/wiki/Laminar_set_family), which is equivalent to a rooted tree hierarchy.
[^morse]: When $p$ is a smooth [Morse function](https://en.wikipedia.org/wiki/Morse_theory), this minimax value $\lambda^*(A, A')$ is attained at an index-$1$ saddle point $x^*$ where $\nabla p(x^*) = 0$ and the Hessian $\nabla^2 p(x^*)$ has one positive and $d - 1$ negative eigenvalues.
[^1]: Hartigan, J. A. (1981). *Consistency of single linkage for high-density clusters*. Journal of the American Statistical Association, 76(374), 388–394.
[^2]: Chaudhuri, K., & Dasgupta, S. (2010). *Rates of convergence for the cluster tree*. Advances in Neural Information Processing Systems (NeurIPS), 343–351.
[^3]: Campello, R. J. G. B., Moulavi, D., Zimek, A., & Sander, J. (2013). *A framework for semi-supervised and unsupervised optimal extraction of clusters from hierarchies*. Data Mining and Knowledge Discovery, 27(3), 344–371.
[^4]: Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-based clustering based on hierarchical density estimates*. PAKDD, 160–172.
[^5]: Chaudhuri, K., Dasgupta, S., Kpotufe, S., & von Luxburg, U. (2014). *Consistent procedures for cluster tree estimation and pruning*. IEEE Transactions on Information Theory, 60(12), 7900–7912 ([arXiv:1406.1546](https://arxiv.org/abs/1406.1546)).
[^kvl]: Kpotufe, S., & von Luxburg, U. (2011). *Pruning nearest neighbor cluster trees*. Proceedings of the 28th International Conference on Machine Learning (ICML), 225–232 ([arXiv:1105.0540](https://arxiv.org/abs/1105.0540)).
[^ebw]: Eldridge, J., Belkin, M., & Wang, Y. (2015). *Beyond Hartigan consistency: merge distortion metric for hierarchical clustering*. Proceedings of the 28th Conference on Learning Theory (COLT), PMLR 40:588–606 ([arXiv:1506.06422](https://arxiv.org/abs/1506.06422)).
[^6]: Rolle, A., & Scoccola, L. (2024). *Stable and consistent density-based clustering via multiparameter persistence*. Journal of Machine Learning Research, 25(158), 1–74 ([JMLR 21-1185](https://www.jmlr.org/papers/volume25/21-1185/21-1185.pdf)).
[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, scikit-learn, SciPy, Rust `--release`, single-threaded `float64` (`just bench-data apps`).
