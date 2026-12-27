# Well-Separated Pair Decomposition

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/wspd.rs" title="Rust module spatial_trees_core::wspd"><span class="mt-badge-key">rust</span><span class="mt-badge-val">wspd</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/wspd (57.6 KB gz)"><span class="mt-badge-key">wasm/wspd</span><span class="mt-badge-val">57.6 KB gz</span></a>
</p>

Given a finite metric space $S$ and a separation factor $s > 0$, two disjoint subsets $A, B \subseteq S$ are $s$-well-separated if they can be enclosed by balls $B(c_A, \rho)$ and $B(c_B, \rho)$ of equal radius $\rho = \max(\rho_A, \rho_B)$ separated by at least $s\rho$:

$$
d(c_A, c_B) - 2\rho \ge s\rho \iff d(c_A, c_B) \ge (s + 2)\rho.
$$

A [well-separated pair decomposition (WSPD)](https://en.wikipedia.org/wiki/Well-separated_pair_decomposition)[^1] of $S$ is a family $\mathcal{W} = \{(A_1, B_1), \dots, (A_m, B_m)\}$ of $s$-well-separated pairs such that every unordered pair of distinct-location points $\{p, q\} \subset S$ belongs to $A_i \times B_i$ for a unique index $i \in \{1, \dots, m\}$. Built over a Callahan–Kosaraju [SplitTree][spatial_trees.split_tree.SplitTree], $\mathcal{W}$ has size $m = O(s^d n)$ (or $O(s^{O(d_D)} n)$ over a [GreedyTree][spatial_trees.greedy_tree.GreedyTree] or [CoverTree][spatial_trees.covertree.CoverTree] in a doubling metric space).

```python exec="on" html="1"
import numpy as np
from spatial_trees import Wspd, to_svg

rng = np.random.default_rng(19)
pts = np.vstack(
    [
        rng.normal([2.2, 3.0], 0.75, size=(16, 2)),
        rng.normal([7.6, 6.4], 0.85, size=(16, 2)),
        rng.normal([6.8, 1.8], 0.55, size=(12, 2)),
    ]
)
print(to_svg(Wspd(pts, s=2.5), width=660, height=290))
```

## Geometric algorithms from one decomposition

For any pair $(A, B) \in \mathcal{W}$ and any points $a, a' \in A$ and $b, b' \in B$, the triangle inequality gives $d(a, a') \le 2\rho \le \tfrac{2}{s} d(a, b)$ and $d(a', b') \le \left(1 + \tfrac{4}{s}\right) d(a, b)$. Selecting $s$ appropriately yields linear-time or $O(m \log m)$ solvers for seven classical proximity and graph problems.

=== "Closest & $k$-closest pairs"

    ```python exec="on" source="material-block" session="wspd-apps"
    import numpy as np
    from spatial_trees import SplitTree, Wspd, closest_pair, k_closest_pairs

    rng = np.random.default_rng(7)
    pts = rng.uniform(-10.0, 10.0, size=(200, 2))
    st = SplitTree(pts)
    w = Wspd(st, s=2.5)

    cp = closest_pair(w)
    kcp = k_closest_pairs(w, 5)
    print(f"WSPD pairs={w.n_pairs}, closest={cp}")
    print(f"5-closest dists={np.round(kcp.distances, 4).tolist()}")
    ```

=== "$t$-Spanner"

    ```python exec="on" source="material-block" session="wspd-apps"
    from spatial_trees import t_spanner

    sp_greedy = t_spanner(st, t=2.0)  # default: method="greedy" (linear-space exact greedy)
    sp_pruned = t_spanner(st, t=2.0, method="pruned")
    sp_wspd = t_spanner(st, t=2.0, method="wspd")
    print(
        f"edges (n=200, t=2.0): greedy={len(sp_greedy.edges)}, "
        f"pruned={len(sp_pruned.edges)}, wspd={len(sp_wspd.edges)}"
    )
    ```

=== "$(1 - \varepsilon)$-Diameter"

    ```python exec="on" source="material-block" session="wspd-apps"
    from spatial_trees import approx_diameter

    diam = approx_diameter(st, eps=0.05)
    print(f"pair={diam.pair}, bracket=[{diam.distance:.3f}, {diam.upper_bound:.3f}]")
    ```

=== "All-NN"

    ```python exec="on" source="material-block" session="wspd-apps"
    exact_nn = w.all_nearest_neighbors(approx=False)
    approx_nn = w.all_nearest_neighbors(approx=True)
    ratio = float(np.max(approx_nn.distances / np.maximum(exact_nn.distances, 1e-15)))
    print(f"exact 1-NN mean={exact_nn.distances.mean():.3f}, max approx ratio={ratio:.3f}")
    ```

=== "Approx & Exact MST"

    ```python exec="on" source="material-block" session="wspd-apps"
    from spatial_trees import approx_mst

    mst_app = approx_mst(st, eps=0.1)
    mst_bcp = w.mst(method="bcp")
    err_pct = 100.0 * (mst_app.total_weight / mst_bcp.total_weight - 1.0)
    print(
        f"exact BCP={mst_bcp.total_weight:.3f}, approx(eps=0.1)={mst_app.total_weight:.3f} (+{err_pct:.2f}%)"
    )
    ```

## Metric WSPDs beyond Euclidean space

Because the underlying Rust `WspdTree` trait depends only on enclosing ball radii and center distances, [Wspd][spatial_trees.wspd.Wspd] also accepts a [GreedyTree][spatial_trees.greedy_tree.GreedyTree] or [CoverTree][spatial_trees.covertree.CoverTree] over any metric space (such as geodesic `haversine` distances on $S^2$).

```python exec="on" source="material-block" session="wspd-metric"
import numpy as np
from spatial_trees import GreedyTree, Wspd, prim_mst

rng = np.random.default_rng(13)
geo = np.column_stack([rng.uniform(-1.2, 1.2, 120), rng.uniform(-2.8, 2.8, 120)])
gt = GreedyTree(geo, metric="haversine")
w_geo = Wspd(gt, s=2.5)
bcp = w_geo.mst(method="bcp")
ref = prim_mst(geo, metric="haversine")
print(
    f"haversine WSPD pairs={w_geo.n_pairs}, exact MST={bcp.total_weight:.4f} (ref={ref.total_weight:.4f})"
)
```

## Separation factors and guarantees

| Problem | Required $s$ | Guarantee | Entry point |
|---|---|---|---|
| Exact closest pair | $s > 2$ | Exact global minimum | [closest_pair][spatial_trees.wspd.closest_pair] |
| Exact $k$-closest pairs | $s > 0$ | Exact sorted $k$ pairs | [k_closest_pairs][spatial_trees.wspd.k_closest_pairs] |
| Geometric $t$-spanner (`greedy`) | Any $s > 0$ (or direct tree) | Exact greedy $t$-spanner, $O(n)$ space | [t_spanner][spatial_trees.wspd.t_spanner] |
| Geometric $t$-spanner (`pruned`) | $s_1 = c(\sqrt{t} + 1)/(\sqrt{t} - 1)$ | Certified stretch $\le t$, pruned via A\* | `t_spanner(..., method="pruned")` |
| Geometric $t$-spanner (`wspd`) | $s = c(t + 1) / (t - 1)$ ($c = 2$ center, $4$ box) | Certified stretch $\le t$ | `t_spanner(..., method="wspd")` |
| All-nearest neighbors | $s > 2$ | Exact or $(1 + 2/s)$-approx | [Wspd.all_nearest_neighbors][spatial_trees.wspd.Wspd.all_nearest_neighbors] |
| $(1 - \varepsilon)$-diameter | $s = 4 / \varepsilon$ | $(1 - \varepsilon)D \le \hat{D} \le D \le U$ | [approx_diameter][spatial_trees.wspd.approx_diameter] |
| $(1 + \varepsilon)$-MST | $s = \max(4/\varepsilon, 2.05)$ | Weight $\le (1 + \varepsilon) w(\mathrm{MST})$ | [approx_mst][spatial_trees.wspd.approx_mst] |
| Exact MST (BCP) | $s > 2$ | Exact MST weight | `wspd.mst(method="bcp")` |

??? info "Why `t_spanner` defaults to linear-space WSPD-backed greedy (`method=\"greedy\"`)"
    Direct Callahan–Kosaraju representative WSPD spanners (`method="wspd"`) emit one edge per well-separated pair at separation $s = c(t + 1)/(t - 1)$ ($c = 2$ for ball-center trees `GreedyTree` and `CoverTree`; $c = 4$ for `SplitTree`). Because the number of pairs scales as $O(s^d n)$, raw WSPD $2$-spanners in 2D routinely contain $50n$–$100n$ edges, far denser than greedy spanners or Delaunay triangulations[^4].

    To obtain near-minimal edge counts in $O(n)$ memory across arbitrary dimensions and metric spaces, `t_spanner` defaults to the WSPD-backed exact greedy framework of Alewijnse, Bouts, ten Brink, and Buchin[^2] and Bouts, ten Brink, and Buchin[^3]. The solver seeds internal child-node pairs from the hierarchy in $O(n)$ space, pops pairs in ascending lower-bound distance order, and prunes any well-separated subtree pair $(u, v)$ in its entirety once an admissible metric A\* search (accelerated by an $O(n)$-space cache of single-source shortest-path hubs) certifies $\delta_G(\mathrm{rep}_u, \mathrm{rep}_v) \le t \cdot (d_{\min}(u, v) - r_u - r_v)$. This produces the exact greedy $t$-spanner (`~1.4n` edges in 2D at $t = 2.0$) without ever materializing $\binom{n}{2}$ pairs.

[^1]: Callahan, P. B., & Kosaraju, S. R. (1995). *A decomposition of multidimensional point sets with applications to $k$-nearest-neighbors and $n$-body potential fields*. Journal of the ACM, 42(1), 67–90.
[^2]: Alewijnse, S. P. A., Bouts, Q. W., ten Brink, A. P., & Buchin, K. (2015). *Computing the greedy spanner in linear space*. Algorithmica, 73(3), 589–606 (preliminary version in *ESA* 2013).
[^3]: Bouts, Q. W., ten Brink, A. P., & Buchin, K. (2014). *A framework for computing the greedy spanner*. Proceedings of the 16th Workshop on Algorithm Engineering and Experiments (*ALENEX* 2014), 11–19.
[^4]: Farshi, M., & Gudmundsson, J. (2009). *Experimental study of geometric $t$-spanners*. ACM Journal of Experimental Algorithmics, 14(1.3).
