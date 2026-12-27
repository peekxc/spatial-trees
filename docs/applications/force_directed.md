# Force-Directed Graph Layout

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/dual_tree/barnes_hut.rs" title="Rust module spatial_trees_core::dual_tree::barnes_hut"><span class="mt-badge-key">rust</span><span class="mt-badge-val">barnes_hut</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/kernels (36.5 KB gz)"><span class="mt-badge-key">wasm/kernels</span><span class="mt-badge-val">36.5 KB gz</span></a>
</p>

[Force-directed graph drawing](https://en.wikipedia.org/wiki/Force-directed_graph_drawing) embeds a graph $G = (V, E)$ in the plane by modeling vertices as mutually repelling particles and edges as elastic springs. Because every vertex repels every other vertex, naive implementations such as NetworkX's `spring_layout` evaluate all $\binom{n}{2}$ pairwise differences per iteration and scale as $O(n^2)$.

Replacing that all-pairs loop with planar [Barnes–Hut kernel summation](../algorithms/kernel_sums.md) via [QuadTree.barnes_hut][spatial_trees.quadtree.QuadTree.barnes_hut] drops each iteration to $O(n \log n + \lvert E \rvert)$ time while keeping the entire solver to roughly twenty lines of NumPy.

## The Fruchterman–Reingold model

In the [Fruchterman–Reingold](https://en.wikipedia.org/wiki/Force-directed_graph_drawing) formulation with ideal edge length $k > 0$, each vertex $i \in V$ at position $x_i \in \mathbb{R}^2$ experiences an all-pairs repulsive force and a neighbor-only attractive force:

$$
F_{\text{rep}}(x_i) = k^2 \sum_{j \ne i} \frac{x_i - x_j}{\|x_i - x_j\|_2^2 + \varepsilon^2},
\qquad
F_{\text{attr}}(x_i) = -\sum_{(i, j) \in E} \frac{\|x_i - x_j\|_2}{k} (x_i - x_j).
$$

The repulsive sum is $k^2$ times the built-in [InverseDistance][spatial_trees.quadtree.InverseDistance] vector kernel, so the compiled Rust core evaluates it directly without any custom kernel code. The small softening parameter $\varepsilon > 0$ prevents division by zero if two vertices coincide.

## Step-by-step implementation

A synthetic three-community graph ($n = 72$ vertices, three dense clusters joined by sparse bridge edges) serves as a small testbed whose structure is immediately visible once untangled from random coordinates.

```python exec="on" source="material-block" session="fdl"
import math
import numpy as np
from spatial_trees import InverseDistance, QuadTree

rng = np.random.default_rng(7)
c_size, n_comm = 24, 3
n = c_size * n_comm
edges = [
    (c * c_size + i, c * c_size + j)
    for c in range(n_comm)
    for i in range(c_size)
    for j in range(i + 1, c_size)
    if rng.random() < 0.25
]
for c in range(n_comm):
    nxt = (c + 1) % n_comm
    edges.extend((c * c_size + b, nxt * c_size + b) for b in range(3))

edges = np.asarray(edges, dtype=np.int64)
pos0 = rng.uniform(0.0, 1.0, size=(n, 2))
```

Each iteration indexes the current coordinates into a [QuadTree][spatial_trees.quadtree.QuadTree] and evaluates the softened $1 / d$ repulsive force across all $n$ vertices at once.

```python exec="on" source="material-block" session="fdl"
def repulsive_forces(
    pos: np.ndarray,
    k: float,
    *,
    theta: float = 0.8,
    eps: float = 1e-4,
    order: int = 0,
) -> np.ndarray:
    qt = QuadTree(pos, leaf_size=8)
    res = qt.barnes_hut(
        kernel=InverseDistance(eps=eps),
        order=order,
        theta=theta,
        exclude_self=True,
    )
    return (k * k) * res.values
```

Attractive spring forces touch only the $\lvert E \rvert$ edges and accumulate onto endpoint arrays via `np.add.at`. A cooling temperature $t > 0$ caps each vertex's step length so early oscillations settle smoothly.

```python exec="on" source="material-block" session="fdl"
def fruchterman_reingold(
    pos0: np.ndarray,
    edges: np.ndarray,
    *,
    iterations: int = 80,
    theta: float = 0.8,
    eps: float = 1e-4,
    order: int = 0,
) -> np.ndarray:
    pos = np.array(pos0, dtype=np.float64, copy=True)
    u, v = edges[:, 0], edges[:, 1]
    k = 1.0 / math.sqrt(len(pos))
    temp = float(np.max(pos.max(axis=0) - pos.min(axis=0))) * 0.1
    dt = temp / (iterations + 1)

    for _ in range(iterations):
        disp = repulsive_forces(pos, k, theta=theta, eps=eps, order=order)
        diff = pos[u] - pos[v]
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        attr = diff * (dist / k)
        np.add.at(disp, u, -attr)
        np.add.at(disp, v, attr)
        norm = np.maximum(np.linalg.norm(disp, axis=1, keepdims=True), 1e-12)
        pos += (disp / norm) * np.minimum(norm, temp)
        temp -= dt
    return pos


pos = fruchterman_reingold(pos0, edges, iterations=80)
```

Running eighty iterations separates the three random-start communities into clean clusters while preserving the inter-cluster bridges.

```python exec="on" html="1" session="fdl"
# markdown-exec: hide
def _panel(pts: np.ndarray, ox: float, title: str) -> list[str]:
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    scale = min(240.0 / span[0], 200.0 / span[1])
    px = ox + 20.0 + (240.0 - span[0] * scale) * 0.5 + (pts[:, 0] - lo[0]) * scale
    py = 40.0 + (200.0 - span[1] * scale) * 0.5 + (hi[1] - pts[:, 1]) * scale
    palette = ("#dc2626", "#2563eb", "#0d9488")
    out = [
        f'<rect x="{ox:.1f}" y="10" width="280" height="244" rx="7" '
        'fill="#f8fafc" stroke="#e2e8f0"/>',
        f'<text x="{ox + 140:.1f}" y="28" text-anchor="middle" '
        'font-family="Inter,system-ui,sans-serif" font-size="11.5" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
    ]
    for a, b in edges:
        ia, ib = int(a), int(b)
        same = (ia // c_size) == (ib // c_size)
        col = "#94a3b8" if same else "#f59e0b"
        op = "0.28" if same else "0.65"
        sw = "0.9" if same else "1.3"
        out.append(
            f'<line x1="{px[ia]:.1f}" y1="{py[ia]:.1f}" '
            f'x2="{px[ib]:.1f}" y2="{py[ib]:.1f}" '
            f'stroke="{col}" stroke-width="{sw}" opacity="{op}"/>'
        )
    for i in range(n):
        col = palette[i // c_size]
        out.append(
            f'<circle cx="{px[i]:.1f}" cy="{py[i]:.1f}" r="3.4" '
            f'fill="{col}" stroke="#ffffff" stroke-width="0.7"/>'
        )
    return out


parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Random initial positions versus converged Barnes-Hut layout" '
    'viewBox="0 0 600 264" width="600" height="264" '
    'style="max-width:100%;height:auto;display:block;margin:0.6rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">'
]
parts.extend(_panel(pos0, 12.0, "Initial random positions (n = 72)"))
parts.append(
    '<text x="300" y="136" text-anchor="middle" '
    'font-family="Inter,system-ui,sans-serif" font-size="16" '
    'fill="#64748b">→</text>'
)
parts.extend(_panel(pos, 308.0, "After 80 Barnes–Hut iterations (θ = 0.8)"))
parts.append("</svg>")
print("".join(parts))
```

## Scaling vs. `networkx.spring_layout`

The quadratic bottleneck becomes stark once $n$ reaches a few hundred vertices. The comparison below times fifty Fruchterman–Reingold iterations on sparse Barabási–Albert graphs ($m = 3$, $\lvert E \rvert \approx 3n$) against `networkx.spring_layout(..., method="force")` (NetworkX's 50-iteration NumPy $O(n^2)$ Fruchterman–Reingold loop), both running single-threaded in `float64`[^env].

```python exec="on" html="1" session="fdl-bench"
# markdown-exec: hide
import importlib
import docs._bench_charts as _bc

importlib.reload(_bc)
from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

rows_raw = load_results("applications")["force_directed"]
ns = [r["n"] for r in rows_raw]
bh0 = [r["bh0_ms"] for r in rows_raw]
bh2 = [r["bh2_ms"] for r in rows_raw]
nx_f = [r["nx_force_ms"] for r in rows_raw]

cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in ns]
rows = [
    {"group": "spatial-trees (1T, θ = 0.8)"},
    {
        "label": "QuadTree BH (order=0)",
        "lib_key": "bh_order0",
        "values": {f"n{v}": t for v, t in zip(ns, bh0, strict=True)},
        "tips": {
            f"n{v}": f"{t:.1f} ms ({nf / t:.1f}× vs. NetworkX)"
            for v, t, nf in zip(ns, bh0, nx_f, strict=True)
        },
    },
    {
        "label": "QuadTree BH (order=2)",
        "lib_key": "bh_order2",
        "values": {f"n{v}": t for v, t in zip(ns, bh2, strict=True)},
        "tips": {
            f"n{v}": f"{t:.1f} ms ({nf / t:.1f}× vs. NetworkX)"
            for v, t, nf in zip(ns, bh2, nx_f, strict=True)
        },
    },
    {"group": "External baseline (1T)"},
    {
        "label": "networkx.spring_layout",
        "lib_key": "nx_spring",
        "pill": "force",
        "values": {f"n{v}": t for v, t in zip(ns, nx_f, strict=True)},
        "tips": {
            f"n{v}": f"{t:.1f} ms (50 iterations, method='force')"
            for v, t in zip(ns, nx_f, strict=True)
        },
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
        ref_label="networkx.spring_layout",
        unit="ms (50 iters)",
        precision=1,
        footnote="Barabási–Albert graphs (m=3), single-threaded f64; reproduce via `just bench-data apps`.",
    )
)
print(
    render_scaling_chart(
        "50-Iteration Fruchterman–Reingold Runtime (1T, Barabási–Albert m=3)",
        [f"n={v:,}" for v in ns],
        [
            ("bh_order0", bh0),
            ("bh_order2", bh2),
            ("nx_spring", nx_f),
        ],
        x_title="Number of vertices n",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=205,
    )
)
```

At $n = 4{,}000$, fifty iterations finish in **0.13 s** with `QuadTree.barnes_hut` versus **12.7 s** in `networkx.spring_layout(method="force")` (a **101×** single-threaded speedup). Enabling `--features parallel` accelerates larger layouts further across all CPU cores via Rayon.

??? info "Notes on NetworkX `method='auto'` and accuracy"
    - Starting in NetworkX 3.5+, `spring_layout(..., method="auto")` switches from `method="force"` to SciPy L-BFGS energy minimization (`method="energy"`) for $n \ge 500$. That solver still evaluates an $O(n^2)$ objective per step and required `15.1 s` at $n = 4{,}000$ (`76×` slower than `order=0` Barnes–Hut).
    - During layout annealing, `order=0` with $\theta \in [0.7, 1.0]$ and `leaf_size=8` is usually sufficient because small far-field force approximations do not alter qualitative graph structure. Switching to `order=2` adds second-moment terms at roughly 10% extra runtime when tighter force fidelity is desired.
    - For very large graphs, calling [dual_kernel_sum][spatial_trees.dual_tree.dual_kernel_sum] (`dual_kernel_sum(qt, kernel=InverseDistance(eps=1e-4), order=1, theta=0.8)`) evaluates the same repulsive kernel via three-pass dual-tree Taylor FMM in $O(n)$ post-build time instead of $O(n \log n)$.

## Other repulsive force laws

Switching to a different layout family requires changing only the kernel descriptor (or supplying a custom summary protocol for non-standard potentials). Each tab below shows the minimal change to `repulsive_forces`.

=== "ForceAtlas2 / LinLog"

    Degree-weighted repulsion scales interactions by $(d_i + 1)(d_j + 1)$ to prevent high-degree hubs from pulling peripheral leaves into the center. Passing vertex weights into [QuadTree][spatial_trees.quadtree.QuadTree] handles the source factor $d_j + 1$ inside the tree summaries, and multiplying the output applies $d_i + 1$.

    ```python exec="on" source="material-block" session="fdl"
    deg = np.bincount(edges.ravel(), minlength=n).astype(np.float64)
    w = deg + 1.0
    qt = QuadTree(pos, weights=w, leaf_size=8)
    fa2_rep = w[:, None] * qt.barnes_hut(kernel=InverseDistance(eps=1e-4), order=0, theta=0.8).values
    print("ForceAtlas2 force shape:", fa2_rep.shape)
    ```

=== "Coulomb / Hu"

    Classical electrostatic and Yifan Hu multilevel layouts use an inverse-square force magnitude $1 / \|r\|_2^2$, corresponding to $r / (\|r\|_2^2 + \varepsilon^2)^{3/2}$. Swapping [InverseDistance][spatial_trees.quadtree.InverseDistance] for [InverseSquare][spatial_trees.quadtree.InverseSquare] gives exact compiled support for both `order=0` and `order=2`.

    ```python exec="on" source="material-block" session="fdl"
    from spatial_trees import InverseSquare

    qt = QuadTree(pos, leaf_size=8)
    hu_rep = qt.barnes_hut(kernel=InverseSquare(eps=1e-4), order=0, theta=0.8).values
    print("InverseSquare force shape:", hu_rep.shape)
    ```

=== "Student-t / t-SNE"

    Neighbor-embedding layouts such as $t$-SNE replace singular $1 / d^p$ potentials with a heavy-tailed Student-$t$ gradient $r / (1 + \|r\|_2^2 / h^2)^2$ that avoids short-range blow-ups without explicit softening. The built-in [Cauchy][spatial_trees.quadtree.Cauchy] vector kernel implements this gradient directly.

    ```python exec="on" source="material-block" session="fdl"
    from spatial_trees import Cauchy

    qt = QuadTree(pos, leaf_size=8)
    tsne_rep = qt.barnes_hut(kernel=Cauchy(bandwidth=1.0), order=0, theta=0.8).values
    print("Cauchy force shape:", tsne_rep.shape)
    ```

=== "Custom force law"

    Non-standard potentials—such as an inverse-cube repulsion $r / (\|r\|_2^2 + \varepsilon^2)^2$—can be prototyped directly from Python through [QuadTree.evaluate_kernel][spatial_trees.quadtree.QuadTree.evaluate_kernel] by supplying point-summary, merge, and direct/far-field callbacks. For production speed on a custom kernel, implement the `KernelSum` trait in `crates/spatial_trees-core`.

    ```python exec="on" source="material-block" session="fdl"
    def inv_cube(t: np.ndarray, x: np.ndarray, w: float) -> np.ndarray:
        r = t - x
        d2 = float(r[0] * r[0] + r[1] * r[1]) + 1e-4
        return (w / (d2 * d2)) * r


    def merge_cells(a: tuple[float, np.ndarray], b: tuple[float, np.ndarray]):
        w = a[0] + b[0]
        return (w, (a[0] * a[1] + b[0] * b[1]) / w)


    qt = QuadTree(pos, leaf_size=8)
    custom = qt.evaluate_kernel(
        from_point=lambda p, w: (w, p.copy()),
        merge=merge_cells,
        center=lambda s: s[1],
        direct=inv_cube,
        far_field=lambda t, s: inv_cube(t, s[1], s[0]),
        theta=0.8,
    )
    print("Custom force shape:", custom.values.shape)
    ```

## Practical caveats

- Planar [QuadTree][spatial_trees.quadtree.QuadTree] and `barnes_hut` operate in $\mathbb{R}^2$; 3D force-directed layouts are not supported without a 3D octree.
- Moving vertices require rebuilding `QuadTree(pos)` on each iteration, which stays sub-millisecond up to tens of thousands of vertices.
- Built-in kernels (`InverseDistance`, `InverseSquare`, `Cauchy`) execute entirely in Rust with the GIL released, whereas `evaluate_kernel` invokes Python callbacks per cell interaction and is intended for prototyping rather than large-scale loops.

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, NetworkX 3.7, Rust `--release`, single-threaded `float64`.
