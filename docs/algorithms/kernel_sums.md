---
icon: lucide/sigma
---

# Hierarchical Kernel Sums

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/dual_tree/barnes_hut.rs" title="Rust module spatial_trees_core::dual_tree::{barnes_hut,fmm}"><span class="mt-badge-key"></span><span class="mt-badge-val">dual_tree::{barnes_hut,fmm}</span></a>
--8<-- "docs/_includes/badges/wasm_kernels.html"
</p>

Given a planar source set $X \subset \mathbb{R}^2$ with source values $w_x$, a target set $T \subset \mathbb{R}^2$, and a smooth pairwise kernel $K : \mathbb{R}^2 \times \mathbb{R}^2 \to \mathbb{R}^q$, the all-pairs kernel summation problem evaluates

$$
\Phi(t) = \sum_{x \in X} w_x \, K(t, x) \qquad \text{for every } t \in T.
$$

Direct summation requires $\Theta(m n)$ kernel evaluations. Organizing $X$ in a [QuadTree][spatial_trees.quadtree.QuadTree] reduces this cost to $O((m + n) \log n)$ via single-tree [Barnes–Hut summation](https://en.wikipedia.org/wiki/Barnes%E2%80%93Hut_simulation)[^1], or to $O(m + n)$ post-build time via dual-tree Taylor Fast Multipole evaluation ([dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum])[^3][^4] when targets are indexed in a second tree.

Kernel sums of this form unify repulsive layout gradients, [kernel density estimation](https://en.wikipedia.org/wiki/Kernel_density_estimation), radial basis interpolation, and two-dimensional Green's-function evaluations. The engine in `spatial_trees` separates spatial traversal from both the cell summary and the kernel formula so built-in compiled kernels and arbitrary caller-defined expansions share one mathematical framework.

```python exec="on" html="1" session="ks-open-svg"
svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 236" width="720" height="236" role="img" aria-label="Single-tree Barnes-Hut point-to-cell opening criterion versus dual-tree cell-to-cell opening criterion" style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">
  <rect x="0.5" y="0.5" width="719" height="235" rx="8" fill="#ffffff" stroke="#d8dee9"/>
  <text x="16" y="24" font-size="12" font-weight="600" fill="#1e293b">Far-Field Cell Approximations</text>
  <text x="16" y="40" font-size="10" fill="#64748b">Single-tree Barnes–Hut (left) vs. dual-tree Taylor FMM (right)</text>

  <!-- Left panel: Single-tree Barnes-Hut -->
  <rect x="16" y="52" width="338" height="170" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="28" y="70" font-size="10" fill="#64748b">Single-tree Barnes–Hut: s_v / d &lt; θ</text>
  <rect x="216" y="92" width="94" height="94" rx="4" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
  <circle cx="240" cy="116" r="2.8" fill="#64748b"/>
  <circle cx="282" cy="110" r="2.8" fill="#64748b"/>
  <circle cx="290" cy="154" r="2.8" fill="#64748b"/>
  <circle cx="244" cy="166" r="2.8" fill="#64748b"/>
  <circle cx="268" cy="136" r="5.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.3"/>
  <line x1="76" y1="168" x2="268" y2="136" stroke="#dc2626" stroke-width="1.7" stroke-dasharray="5 3"/>
  <circle cx="76" cy="168" r="5.0" fill="#dc2626" stroke="#ffffff" stroke-width="1.3"/>
  <text x="76" y="186" font-size="10" font-weight="600" fill="#dc2626" text-anchor="middle">t</text>
  <text x="268" y="153" font-size="9.5" font-weight="600" fill="#1d4ed8" text-anchor="middle">c_v</text>
  <text x="263" y="201" font-size="9.5" fill="#2563eb" text-anchor="middle">s_v</text>
  <text x="168" y="143" font-size="10" font-weight="600" fill="#dc2626" text-anchor="middle">d</text>

  <!-- Right panel: Dual-tree cell-to-cell -->
  <rect x="366" y="52" width="338" height="170" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="378" y="70" font-size="10" fill="#64748b">Dual-tree Taylor FMM: (s_u + s_v) / d &lt; θ</text>
  <rect x="394" y="114" width="76" height="76" rx="4" fill="#fef2f2" stroke="#dc2626" stroke-width="1.6"/>
  <circle cx="412" cy="134" r="2.6" fill="#991b1b" opacity="0.65"/>
  <circle cx="448" cy="132" r="2.6" fill="#991b1b" opacity="0.65"/>
  <circle cx="424" cy="172" r="2.6" fill="#991b1b" opacity="0.65"/>
  <circle cx="432" cy="152" r="5.0" fill="#dc2626" stroke="#ffffff" stroke-width="1.3"/>

  <rect x="588" y="92" width="84" height="84" rx="4" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
  <circle cx="608" cy="114" r="2.6" fill="#64748b"/>
  <circle cx="652" cy="112" r="2.6" fill="#64748b"/>
  <circle cx="650" cy="156" r="2.6" fill="#64748b"/>
  <circle cx="614" cy="158" r="2.6" fill="#64748b"/>
  <circle cx="630" cy="134" r="5.0" fill="#2563eb" stroke="#ffffff" stroke-width="1.3"/>

  <line x1="432" y1="152" x2="630" y2="134" stroke="#6c5ce7" stroke-width="1.7" stroke-dasharray="5 3"/>
  <text x="432" y="205" font-size="9.5" fill="#dc2626" text-anchor="middle">s_u (target cell u)</text>
  <text x="630" y="191" font-size="9.5" fill="#2563eb" text-anchor="middle">s_v (source cell v)</text>
  <text x="530" y="135" font-size="10" font-weight="600" fill="#6c5ce7" text-anchor="middle">d</text>
</svg>"""
print(svg)
```

## Cell summaries and Taylor expansion

For any quadtree node $u$ enclosing a nonempty subset $X_u \subseteq X$ with positive total weight $W_u$, define its zeroth-, first-, and second-order central moments as

$$
W_u = \sum_{x \in X_u} w_x, \qquad
c_u = \frac{1}{W_u} \sum_{x \in X_u} w_x \, x, \qquad
M_u = \sum_{x \in X_u} w_x \, (x - c_u)(x - c_u)^\top.
$$

Here $c_u \in \mathbb{R}^2$ is the weighted centroid of $X_u$ and $M_u \in \mathbb{R}^{2 \times 2}$ is its symmetric second central moment matrix. Expanding $K(t, x)$ in the source argument around $c_u$ with displacement $\delta = x - c_u$ by [Taylor's theorem](https://en.wikipedia.org/wiki/Taylor%27s_theorem) yields

$$
K(t, x) = K(t, c_u) + \nabla_x K(t, c_u) \cdot \delta
  + \frac{1}{2} \delta^\top H_x K(t, c_u) \, \delta + O\!\left(\|\delta\|_2^3\right).
$$

Multiplying by $w_x$ and summing over $x \in X_u$, the first-order (linear) term vanishes identically because $\sum_{x \in X_u} w_x (x - c_u) = 0$ by the definition of the weighted centroid $c_u$. Consequently, the order-1 expansion about $c_u$ is algebraically identical to order 0, so centered Taylor expansions step directly from order `0` to order `2`:

$$
\sum_{x \in X_u} w_x \, K(t, x) \approx
\underbrace{W_u \, K(t, c_u)}_{\text{order } 0 \text{ (= order } 1\text{)}}
+ \underbrace{\frac{1}{2} \sum_{\alpha,\beta \in \{0, 1\}} M_{u,\alpha\beta} \, \frac{\partial^2 K(t, c_u)}{\partial x_\alpha \, \partial x_\beta}}_{\text{order } 2 \text{ correction}}.
$$

??? note "Why there is no `order=1` and how signed weights behave"
    Expanding around the geometric box center instead of $c_u$ would produce a nonzero order-1 dipole term and $O(\theta)$ leading error. Centering each cell at its weighted centroid $c_u$ cancels the linear term identically for zero extra runtime cost, making `order=0` already $O(\theta^2)$-accurate and `order=2` $O(\theta^3)$-accurate whenever source weights $w_x \ge 0$ keep $c_u$ inside the cell's convex hull. For signed source signals $b_x \in \mathbb{R}$, decompose $b = b^+ - b^-$ with $b^+ = \max(b, 0)$ and $b^- = \max(-b, 0)$ and subtract the two nonnegative kernel sums so centroids never cancel near zero.

For a cell $u$ with square side length $s_u$, the opening criterion accepts this summary whenever

$$
\frac{s_u}{\|t - c_u\|_2} < \theta,
$$

where $\theta \ge 0$ is the opening angle. Setting $\theta = 0$ disables far-field acceptance while still traversing the quadtree down to every leaf—useful for validating tree traversal parity against exact summation—and keeping $\theta$ fixed while raising the expansion order from `0` to `2` eliminates the leading $O(\theta^2)$ truncation error without changing the number of visited cells.

## Associative merging

Both summary orders are accumulated bottom-up in $O(n)$ time because combining two disjoint child cells $A$ and $B$ requires only their stored summaries. Let $(W_A, c_A, M_A)$ and $(W_B, c_B, M_B)$ denote the summaries of disjoint subsets $X_A$ and $X_B$, and set $\Delta = c_A - c_B$. Then the combined summary $(W, c, M)$ for $X_A \cup X_B$ satisfies

$$
W = W_A + W_B, \qquad
c = \frac{W_A c_A + W_B c_B}{W}, \qquad
M = M_A + M_B + \frac{W_A W_B}{W} \, \Delta \Delta^\top.
$$

This identity is the bivariate form of the [parallel-axis theorem](https://en.wikipedia.org/wiki/Parallel_axis_theorem) (equivalently, the parallel covariance merge formula of Chan, Golub, and LeVeque[^2]). Because the merge operator is associative, the quadtree computes every internal cell's exact central moments in a single post-order pass without revisiting leaf points.

## Built-in kernels

Let $r = t - x \in \mathbb{R}^2$ denote the displacement from source $x$ to target $t$, with $\varepsilon \ge 0$ a regularization length, $h > 0$ a scale bandwidth, and $s = \sqrt{3}\|r\|_2 / h$. The compiled Rust engine ships eight analytical kernels (three vector kernels and five scalar kernels, including the Gaussian, Laplace, scalar Cauchy, and Matérn-3/2 families) with exact closed-form order-0 and order-2 derivatives:

$$
\begin{aligned}
K_{\text{inv2}}(t, x) &= \frac{r}{\left(\|r\|_2^2 + \varepsilon^2\right)^{3/2}}, &
K_{\text{inv1}}(t, x) &= \frac{r}{\|r\|_2^2 + \varepsilon^2}, &
K_{\text{cauchy}}(t, x) &= \frac{r}{\left(1 + \|r\|_2^2 / h^2\right)^2}, \\[6pt]
K_{\text{gauss}}(t, x) &= \exp\!\left(-\frac{\|r\|_2^2}{2 h^2}\right), &
K_{\text{laplace}}(t, x) &= \exp\!\left(-\frac{\|r\|_2}{h}\right), &
K_{\text{sc}}(t, x) &= \frac{1}{1 + \|r\|_2^2 / h^2}, \\[6pt]
K_{\text{m32}}(t, x) &= (1 + s)\exp(-s), &
K_{\text{log}}(t, x) &= -\frac{1}{2} \ln\!\left(\|r\|_2^2 + \varepsilon^2\right).
\end{aligned}
$$

Each kernel can be passed to [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] either as a typed descriptor object or by its string identifier.

| Kernel | Formula ($r = t - x$) | Output | API |
|---|---|---|---|
| Inverse-square | $r / (\lVert r \rVert_2^2 + \varepsilon^2)^{3/2}$ | `(m, 2)` vector | [InverseSquare][spatial_trees.quadtree.InverseSquare] |
| Inverse-distance | $r / (\lVert r \rVert_2^2 + \varepsilon^2)$ | `(m, 2)` vector | [InverseDistance][spatial_trees.quadtree.InverseDistance] |
| Cauchy (vector) | $r / (1 + \lVert r \rVert_2^2 / h^2)^2$ | `(m, 2)` vector | [Cauchy][spatial_trees.quadtree.Cauchy] |
| Gaussian | $\exp(-\lVert r \rVert_2^2 / (2 h^2))$ | `(m,)` scalar | [Gaussian][spatial_trees.quadtree.Gaussian] |
| Laplace | $\exp(-\lVert r \rVert_2 / h)$ | `(m,)` scalar | [Laplace][spatial_trees.quadtree.Laplace] |
| Scalar Cauchy | $1 / (1 + \lVert r \rVert_2^2 / h^2)$ | `(m,)` scalar | [ScalarCauchy][spatial_trees.quadtree.ScalarCauchy] |
| Matérn-3/2 | $(1 + s)\exp(-s)$, $s = \sqrt{3}\lVert r \rVert_2 / h$ | `(m,)` scalar | [Matern32][spatial_trees.quadtree.Matern32] |
| Logarithmic | $-\tfrac{1}{2} \ln(\lVert r \rVert_2^2 + \varepsilon^2)$ | `(m,)` scalar | [Logarithmic][spatial_trees.quadtree.Logarithmic] |

## Comparing expansion orders

Fixing a planar point set and opening angle $\theta = 0.5$ isolates the accuracy gain of adding the second-moment Hessian contraction (`order=2`) over the centroid-only approximation (`order=0`).

=== "Order 0 (centroid)"

    ```python exec="on" source="material-block" session="ks-cmp"
    import numpy as np
    from spatial_trees import InverseSquare, QuadTree

    rng = np.random.default_rng(7)
    pts = rng.uniform(-6.0, 6.0, size=(160, 2))
    tree = QuadTree(pts, leaf_size=4)
    kernel = InverseSquare(eps=0.25)
    exact = tree.barnes_hut(kernel=kernel, theta=0.0).values
    ord0 = tree.barnes_hut(kernel=kernel, order=0, theta=0.5)
    err0 = np.linalg.norm(ord0.values - exact) / np.linalg.norm(exact)
    print(f"order=0 rel_l2={err0:.2e}, direct={ord0.direct_evals}, far={ord0.far_field_evals}")
    ```

=== "Order 2 (second moment)"

    ```python exec="on" source="material-block" session="ks-cmp"
    ord2 = tree.barnes_hut(kernel=kernel, order=2, theta=0.5)
    err2 = np.linalg.norm(ord2.values - exact) / np.linalg.norm(exact)
    print(f"order=2 rel_l2={err2:.2e}, direct={ord2.direct_evals}, far={ord2.far_field_evals}")
    ```

=== "Gaussian / Laplace / Matérn-3/2"

    ```python exec="on" source="material-block" session="ks-cmp"
    from spatial_trees import Gaussian, Laplace, Matern32, ScalarCauchy

    for ker in (Gaussian(2.5), Laplace(2.5), ScalarCauchy(2.5), Matern32(2.5)):
        ref = tree.barnes_hut(kernel=ker, theta=0.0, exclude_self=False).values
        res = tree.barnes_hut(kernel=ker, order=2, theta=0.4, exclude_self=False)
        rel = np.linalg.norm(res.values - ref) / np.linalg.norm(ref)
        print(f"{type(ker).__name__:12s} order=2 rel_l2={rel:.2e}, far={res.far_field_evals}")
    ```

## Dual-tree evaluation (Taylor FMM)

Single-tree Barnes–Hut expands $K(t, x)$ in the source variable $x$ only and walks $T_X$ independently for each target $t$, spending $O(\log n)$ cell evaluations per target. Indexing targets in a second [QuadTree][spatial_trees.quadtree.QuadTree] $T_Q$ allows grouping distant targets as well as distant sources—the central idea behind the [Fast Multipole Method](https://andyljones.com/posts/multipole-methods.html)[^3]—and reduces post-build evaluation to $O(m + n)$ time via the same [dual-tree traversal engine](dual_tree.md) used for proximity search[^4].

For a target cell $u$ centered at $c_u$ with side $s_u$ and a disjoint source cell $v$ with centroid $c_v$, total weight $W_v$, and side $s_v$, the dual-tree engine accepts the pair $(u, v)$ whenever

$$
\frac{s_u + s_v}{\|c_u - c_v\|_2} < \theta.
$$

This two-sided separation criterion mirrors a planar [well-separated pair decomposition](wspd.md), producing $O(\theta^{-2}(m + n))$ accepted cell pairs across all levels. On each accepted pair, expanding $K(t, c_v)$ in the target variable $t$ around $c_u$ yields a local polynomial valid for every target $t \in T_u$:

$$
\sum_{x \in X_v} w_x \, K(t, x) \approx
\underbrace{W_v \, K(c_u, c_v)}_{\text{order } 0}
+ \underbrace{W_v \, D_t K(c_u, c_v) \, (t - c_u)}_{\text{order } 1 \text{ correction}},
$$

where $D_t K(c_u, c_v)$ is the gradient $\nabla_t K(c_u, c_v)^\top$ for scalar kernels or the $2 \times 2$ Jacobian for vector kernels. Evaluation proceeds in three linear-time passes once $T_Q$ and $T_X$ are built: a bottom-up pass accumulates source summaries on $T_X$, the dual-tree traversal accumulates cell-to-cell local models (falling back to direct cell-to-point evaluation on small target leaves and exact point-to-point sums on unseparated leaf pairs), and a top-down pass shifts each parent model to its children and evaluates leaf polynomials at target coordinates.

```python exec="on" html="1" session="ks-fmm-svg"
svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 156" width="740" height="156" role="img" aria-label="Three-pass dual-tree Taylor FMM pipeline" style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">
  <defs>
    <marker id="fmm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect x="0.5" y="0.5" width="739" height="155" rx="8" fill="#ffffff" stroke="#d8dee9"/>
  <text x="16" y="24" font-size="11.5" font-weight="600" fill="#1e293b">Three-Pass Dual-Tree Taylor FMM (O(m + n) after tree construction)</text>

  <rect x="16" y="42" width="196" height="96" rx="6" fill="#f8fafc" stroke="#0984e3" stroke-width="1.3"/>
  <text x="114" y="62" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">1. Upward Pass (T_X)</text>
  <text x="114" y="82" font-size="9" fill="#334155" text-anchor="middle">Leaf summaries (P2M)</text>
  <text x="114" y="99" font-size="9" fill="#334155" text-anchor="middle">Merge children (M2M)</text>
  <text x="114" y="122" font-size="8.5" fill="#64748b" text-anchor="middle">O(n) bottom-up centroids</text>

  <line x1="212" y1="90" x2="246" y2="90" stroke="#64748b" stroke-width="1.4" marker-end="url(#fmm-arr)"/>

  <rect x="250" y="42" width="236" height="96" rx="6" fill="#eef2ff" stroke="#6c5ce7" stroke-width="1.3"/>
  <text x="368" y="62" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">2. Dual-Tree Pass (T_Q × T_X)</text>
  <text x="368" y="82" font-size="9" fill="#334155" text-anchor="middle">(s_u + s_v) / d &lt; θ  →  M2L / M2P</text>
  <text x="368" y="99" font-size="9" fill="#334155" text-anchor="middle">Unseparated leaves  →  exact P2P</text>
  <text x="368" y="122" font-size="8.5" fill="#4338ca" text-anchor="middle">O(m + n) well-separated cell pairs</text>

  <line x1="486" y1="90" x2="520" y2="90" stroke="#64748b" stroke-width="1.4" marker-end="url(#fmm-arr)"/>

  <rect x="524" y="42" width="200" height="96" rx="6" fill="#f0fdf4" stroke="#00b894" stroke-width="1.3"/>
  <text x="624" y="62" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">3. Downward Pass (T_Q)</text>
  <text x="624" y="82" font-size="9" fill="#334155" text-anchor="middle">Shift parent models (L2L)</text>
  <text x="624" y="99" font-size="9" fill="#334155" text-anchor="middle">Evaluate leaf targets (L2P)</text>
  <text x="624" y="122" font-size="8.5" fill="#0f766e" text-anchor="middle">O(m) top-down polynomial shifts</text>
</svg>"""  # markdown-exec: hide
print(svg)  # markdown-exec: hide
```

| Method | Trees | Opening test | Post-build cost | Orders | API |
|---|---|---|---|---|---|
| Direct | None | None | $\Theta(m n)$ | Exact | `theta=0.0` / `evaluate_direct` |
| Barnes–Hut | $T_X$ | $s_v / \lVert t - c_v \rVert_2 < \theta$ | $O((m + n) \log n)$ | `0`, `2` (source) | [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] |
| Dual-tree Taylor FMM | $T_Q, T_X$ | $(s_u + s_v) / \lVert c_u - c_v \rVert_2 < \theta$ | $O(m + n)$ | `0`, `1` (target) | [dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum] |

Calling [dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum] on a single `QuadTree` evaluates monochromatic all-pairs sums; passing both a query tree and a reference tree evaluates bichromatic sums.

=== "Order 0 (constant local)"

    ```python exec="on" source="material-block" session="ks-cmp"
    from spatial_trees import dual_kernel_sum

    dt0 = dual_kernel_sum(tree, kernel=kernel, order=0, theta=0.5, m2p_threshold=0)
    err_dt0 = np.linalg.norm(dt0.values - exact) / np.linalg.norm(exact)
    print(f"order=0 rel_l2={err_dt0:.2e}, p2p={dt0.p2p_evals}, m2l={dt0.m2l_evals}")
    ```

=== "Order 1 (linear local)"

    ```python exec="on" source="material-block" session="ks-cmp"
    dt1 = dual_kernel_sum(tree, kernel=kernel, order=1, theta=0.5, m2p_threshold=0)
    err_dt1 = np.linalg.norm(dt1.values - exact) / np.linalg.norm(exact)
    print(f"order=1 rel_l2={err_dt1:.2e}, p2p={dt1.p2p_evals}, m2l={dt1.m2l_evals}")
    ```

=== "Bichromatic"

    ```python exec="on" source="material-block" session="ks-cmp"
    q_pts = rng.uniform(-6.0, 6.0, size=(80, 2))
    q_tree = QuadTree(q_pts, leaf_size=4)
    g_ker = Gaussian(2.5)
    b_ref = tree.barnes_hut(targets=q_pts, kernel=g_ker, theta=0.0, exclude_self=False).values
    b_dt = dual_kernel_sum(q_tree, tree, kernel=g_ker, order=1, theta=0.4)
    b_err = np.linalg.norm(b_dt.values - b_ref) / np.linalg.norm(b_ref)
    print(f"bichromatic rel_l2={b_err:.2e}, m2l={b_dt.m2l_evals}, m2p={b_dt.m2p_evals}")
    ```

??? info "FMM operator terminology, low-rank matrices, and Black-Box Chebyshev FMM"
    - Traditional FMM literature labels the algebraic steps with three-letter acronyms: `P2M` (`CellSummary::from_point`) and `M2M` (`CellSummary::merge`) build source summaries bottom-up; `M2L` (`DualKernelSum::cell_to_cell`) translates a source summary into a target cell's `LocalModel`; `M2P` (`KernelSum::far_field`) directly evaluates a source summary on a small target leaf; `L2L` (`LocalModel::shift`) translates a parent Taylor polynomial to its children; `L2P` (`LocalModel::eval_at`) evaluates leaf polynomials at target points; and `P2P` (`KernelSum::direct`) sums unseparated leaf pairs directly.
    - From a linear-algebraic viewpoint, the dense $m \times n$ kernel matrix $K_{ij} = K(t_i, x_j)$ is partitioned by the dual-tree traversal into $O(m + n)$ smooth off-diagonal blocks $(u, v)$ plus a sparse diagonal band of near-field leaves. Each smooth block admits a low-rank $\mathcal{H}^2$ factorization $K_{u, v} \approx U_u C_{u, v} V_v^\top$ whose nested bases $V_v$ (source summaries) and $U_u$ (target Taylor models) are applied once upward and once downward.
    - **Black-Box Chebyshev FMM** (Fong & Darve 2009) replaces symbolic Taylor derivatives with $p \times p$ tensor-product Chebyshev interpolation per box, achieving arbitrary accuracy $p$ for any smooth kernel without deriving derivatives. It carries a larger per-cell constant factor ($O(p^3)$–$O(p^4)$) aimed at high-precision PDE solvers and is intentionally outside the scope of `spatial_trees`, which targets compact bundles and fast low-to-moderate accuracy sums via low-order Taylor expansions.

## Custom user-defined expansions

Many applications require source payloads or expansions outside the eight scalar-weight built-ins—for instance, vector-valued source coefficients, directional derivative kernels, higher-order polynomial moments, or custom tensor summaries. Any expansion whose summary space $\mathcal{S}$ satisfies an associative merge rule

$$
\text{merge} : \mathcal{S} \times \mathcal{S} \to \mathcal{S}, \qquad
\text{merge}(\text{merge}(A, B), C) = \text{merge}(A, \text{merge}(B, C))
$$

can be evaluated over a [QuadTree][spatial_trees.quadtree.QuadTree] via [QuadTree.evaluate_kernel][spatial_trees.quadtree.QuadTree.evaluate_kernel] by supplying five functions:

- `from_point(pos, value)` constructs the singleton summary $s \in \mathcal{S}$ for one point $x$ and its source value $v_x$.
- `merge(a, b)` combines two disjoint summaries in $O(1)$ time to accumulate every internal cell bottom-up.
- `center(summary)` returns the 2D expansion center $c_u \in \mathbb{R}^2$ tested against $s_u / \|t - c_u\|_2 < \theta$.
- `direct(target, src_pos, src_value)` evaluates the exact point-to-point kernel $K(t, x; v_x)$ for near-field leaves.
- `far_field(target, summary)` evaluates the cell approximation from $s \in \mathcal{S}$ when a cell passes the opening test.

As a concrete example, consider a directional kernel where each source carries a 2D vector coefficient $v_x \in \mathbb{R}^2$ instead of a scalar weight:

$$
\Phi(t) = \sum_{x \in X} \frac{\langle v_x, \, t - x \rangle}{\|t - x\|_2^2 + \varepsilon^2}.
$$

We summarize each cell $u$ by the tuple $(W_u, c_u, V_u)$ where $W_u = \sum_{x \in X_u} \|v_x\|_2$ weights the expansion center $c_u$ and $V_u = \sum_{x \in X_u} v_x$ is the net vector coefficient.

```python exec="on" source="material-block" session="ks-custom"
import numpy as np
from spatial_trees import QuadTree

rng = np.random.default_rng(13)
pts = rng.uniform(-5.0, 5.0, size=(60, 2))
vecs = rng.normal(size=(60, 2))
qt = QuadTree(pts, leaf_size=4)
```

Next, define the singleton builder, associative merge, and expansion center for the tuple summary `(weight, centroid, net_vector)`.

```python exec="on" source="material-block" session="ks-custom"
def from_point(pos, vec):
    w = float(np.linalg.norm(vec)) + 1e-12
    return (w, np.asarray(pos, dtype=np.float64), np.asarray(vec, dtype=np.float64))


def merge(a, b):
    wa, ca, va = a
    wb, cb, vb = b
    w = wa + wb
    return (w, (wa * ca + wb * cb) / w, va + vb)


def center(summary):
    return summary[1]
```

Define the exact direct interaction and its far-field evaluation using the merged net vector $V_u$ placed at $c_u$.

```python exec="on" source="material-block" session="ks-custom"
def direct(target, src_pos, vec):
    r = target - src_pos
    return np.array([float(np.dot(vec, r)) / (float(np.dot(r, r)) + 0.5)])


def far_field(target, summary):
    return direct(target, summary[1], summary[2])
```

Finally, compare the $\theta = 0.4$ approximation against the exact $\theta = 0$ reference returned by [QuadTree.evaluate_kernel][spatial_trees.quadtree.QuadTree.evaluate_kernel].

```python exec="on" source="material-block" session="ks-custom"
ref = qt.evaluate_kernel(
    from_point=from_point,
    merge=merge,
    center=center,
    direct=direct,
    far_field=far_field,
    values=vecs,
    theta=0.0,
)
approx = qt.evaluate_kernel(
    from_point=from_point,
    merge=merge,
    center=center,
    direct=direct,
    far_field=far_field,
    values=vecs,
    theta=0.4,
)
rel = np.linalg.norm(approx.values - ref.values) / np.linalg.norm(ref.values)
print(f"custom rel_l2={rel:.2e}, direct={approx.direct_evals}, far={approx.far_field_evals}")
```

In Rust (`spatial_trees_core::dual_tree::barnes_hut`), the exact same protocol is expressed zero-overhead via the `CellSummary` and `KernelSum<S>` traits, so custom compiled expansions execute with identical cache locality to the eight built-in kernels.

[^1]: Barnes, J., & Hut, P. (1986). *A hierarchical $O(N \log N)$ force-calculation algorithm*. Nature, 324(6096), 446–449.
[^2]: Chan, T. F., Golub, G. H., & LeVeque, R. J. (1979). *Updating formulae and a pairwise algorithm for computing sample variances*. Stanford University Technical Report STAN-CS-79-773.
[^3]: Greengard, L., & Rokhlin, V. (1987). *A fast algorithm for particle simulations*. Journal of Computational Physics, 73(2), 325–348.
[^4]: Yokota, R. (2012). *An FMM based on dual tree traversal for many-core architectures*. arXiv:1209.3516.
