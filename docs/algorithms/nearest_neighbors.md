---
icon: lucide/crosshair
---

# Nearest Neighbors

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/dual_tree/knn.rs" title="Rust module spatial_trees_core::dual_tree::knn"><span class="mt-badge-key"></span><span class="mt-badge-val">dual_tree::knn</span></a>
--8<-- "docs/_includes/badges/wasm_kdtree.html"
</p>

Given a reference set $X \subset \mathcal{X}$, a query set $Q \subset \mathcal{X}$, and a metric $d : \mathcal{X} \times \mathcal{X} \to [0, \infty)$, the $k$-nearest-neighbor query returns for every $q \in Q$ the $k$ indices $j_0, \dots, j_{k-1} \in X$ minimizing $d(q, x_j)$:

$$
N_k(q) = \underset{S \subseteq X,\, |S| = k}{\arg\min} \sum_{x \in S} d(q, x).
$$

Every metric index in `spatial_trees` ([KdTree][spatial_trees.kdtree.KdTree], [SplitTree][spatial_trees.split_tree.SplitTree], [CoverTree][spatial_trees.covertree.CoverTree], [GreedyTree][spatial_trees.greedy_tree.GreedyTree], and [QuadTree][spatial_trees.quadtree.QuadTree]) exposes one shared query surface returning canonical NumPy arrays and CSR graphs without materializing an $m \times n$ distance matrix.

```python exec="on" html="1" session="nn-fig"
import numpy as np
from spatial_trees import KdTree

rng = np.random.default_rng(17)
pts = rng.uniform(0.6, 9.4, size=(48, 2))
tree = KdTree(pts)
q_knn = np.array([[4.6, 5.2]])
knn = tree.query_knn(q_knn, k=5)
knn_hits = set(int(i) for i in knn.indices[0])
r_knn = float(knn.distances[0, -1])

q_rad = np.array([[3.0, 6.2]])
r_ball = 2.0
rad_graph = tree.query_radius(q_rad, radius=r_ball)
rad_hits = set(int(i) for i in rad_graph.row(0)[0])
box_lo, box_hi = np.array([5.6, 1.8]), np.array([8.8, 5.4])
box_hits = set(int(i) for i in tree.query_box(box_lo, box_hi))

W, H = 720, 276
parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'role="img" aria-label="k-nearest neighbor ball alongside fixed-radius and box range queries" '
    'style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">',
    f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8" fill="#ffffff" stroke="#d8dee9"/>',
    '<text x="16" y="24" font-size="12" font-weight="600" fill="#1e293b">Proximity &amp; Range Queries</text>',
    '<text x="16" y="40" font-size="10" fill="#64748b">Fixed-k neighborhood N₅(q) (left) and closed radius ball B(q, r) &amp; box [l, u] (right)</text>',
]

panels = ((16.0, 52.0, 338.0, 210.0), (366.0, 52.0, 338.0, 210.0))


def _map(rect, x, y):
    x0, y0, w, h = rect
    pad_x, pad_t, pad_b = 20.0, 30.0, 16.0
    s = min((w - 2 * pad_x) / 10.0, (h - pad_t - pad_b) / 10.0)
    ox = x0 + 0.5 * (w - 10.0 * s)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b + 10.0 * s)
    return ox + x * s, oy - y * s, s


# Left panel: k-NN
lr = panels[0]
parts.append(
    f'<rect x="{lr[0]}" y="{lr[1]}" width="{lr[2]}" height="{lr[3]}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>'
)
parts.append(
    f'<text x="{lr[0] + 12}" y="{lr[1] + 18}" font-size="10" fill="#64748b">k-NN query (k = 5)</text>'
)
qx, qy, sc = _map(lr, float(q_knn[0, 0]), float(q_knn[0, 1]))
parts.append(
    f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="{r_knn * sc:.1f}" fill="#dc2626" fill-opacity="0.09" '
    'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4 3"/>'
)
for i in knn_hits:
    px, py, _ = _map(lr, float(pts[i, 0]), float(pts[i, 1]))
    parts.append(
        f'<line x1="{qx:.1f}" y1="{qy:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="#dc2626" stroke-width="1.3" opacity="0.78"/>'
    )
for i in range(len(pts)):
    px, py, _ = _map(lr, float(pts[i, 0]), float(pts[i, 1]))
    col = "#dc2626" if i in knn_hits else "#64748b"
    r = "3.2" if i in knn_hits else "2.2"
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}"/>')
parts.append(
    f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="4.4" fill="#f59e0b" stroke="#ffffff" stroke-width="1.4"/>'
)
parts.append(
    f'<text x="{qx + 8:.1f}" y="{qy - 6:.1f}" font-size="9.5" font-weight="600" fill="#1e293b">q</text>'
)

# Right panel: Radius ball + Box range
rr = panels[1]
parts.append(
    f'<rect x="{rr[0]}" y="{rr[1]}" width="{rr[2]}" height="{rr[3]}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>'
)
parts.append(
    f'<text x="{rr[0] + 12}" y="{rr[1] + 18}" font-size="10" fill="#64748b">Radius ball B(q, r) &amp; box [l, u]</text>'
)
rx, ry, sc2 = _map(rr, float(q_rad[0, 0]), float(q_rad[0, 1]))
parts.append(
    f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="{r_ball * sc2:.1f}" fill="#2563eb" fill-opacity="0.09" '
    'stroke="#2563eb" stroke-width="1.5" stroke-dasharray="4 3"/>'
)
bx0, by0, _ = _map(rr, float(box_lo[0]), float(box_hi[1]))
bx1, by1, _ = _map(rr, float(box_hi[0]), float(box_lo[1]))
parts.append(
    f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1 - bx0:.1f}" height="{by1 - by0:.1f}" '
    'fill="#0d9488" fill-opacity="0.10" stroke="#0d9488" stroke-width="1.5" stroke-dasharray="4 3"/>'
)
for i in range(len(pts)):
    px, py, _ = _map(rr, float(pts[i, 0]), float(pts[i, 1]))
    if i in rad_hits:
        col, r = "#2563eb", "3.1"
    elif i in box_hits:
        col, r = "#0d9488", "3.1"
    else:
        col, r = "#64748b", "2.1"
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}"/>')
parts.append(
    f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.2" fill="#f59e0b" stroke="#ffffff" stroke-width="1.4"/>'
)
parts.append("</svg>")
print("".join(parts))
```

## Exact $k$-nearest neighbors

Build a [KdTree][spatial_trees.kdtree.KdTree] on the reference set $X$ and call [KdTree.query_knn][spatial_trees.kdtree.KdTree.query_knn] on query coordinates $Q$. Results arrive as a [KnnResult][spatial_trees.types.KnnResult] with `(m, k)` integer indices and distances sorted nearest-first (ties broken by ascending point index).

```python exec="on" source="material-block" session="nn-guide"
import numpy as np
from spatial_trees import KdTree

rng = np.random.default_rng(7)
refs = rng.normal(size=(5_000, 3))
queries = rng.normal(size=(256, 3))

tree = KdTree(refs, leaf_size=16)
res = tree.query_knn(queries, k=10)
print(f"indices={res.indices.shape}, distances={res.distances.shape}")
print(f"nearest of query 0: id={res.indices[0, 0]}, dist={res.distances[0, 0]:.4f}")
```

If $k$ exceeds the number of indexed points $n$, the output width clamps cleanly to $\min(k, n)$ instead of returning sentinel padding. Passing `k=1` computes the single nearest neighbor for each query row.

```python exec="on" source="material-block" session="nn-guide"
nearest = tree.query_knn(queries, k=1)
print(f"1-NN shape={nearest.indices.shape}, mean dist={nearest.distances.mean():.4f}")
```

## Self-search and leave-one-out neighbors

When searching a point cloud against itself, each point is at distance $0$ from itself. Use [dual_knn][spatial_trees.dual_tree.dual_knn] with `exclude_self=True` to omit self-pairs directly during dual-tree traversal without requesting $k + 1$ neighbors and slicing columns.

```python exec="on" source="material-block" session="nn-guide"
from spatial_trees import dual_knn

self_nn = dual_knn(tree, k=8, exclude_self=True)
has_self = bool(np.any(self_nn.indices == np.arange(len(refs))[:, None]))
print(f"shape={self_nn.indices.shape}, contains_self={has_self}, prunes={self_nn.stats.prunes}")
```

## Non-Euclidean and general metrics

For coordinate Minkowski norms (`"manhattan"`, `"chebyshev"`, `Minkowski(p)`), pass `metric` directly to `KdTree`. For angular, spherical, statistical, or precomputed finite metric spaces, switch to [CoverTree][spatial_trees.covertree.CoverTree] or [GreedyTree][spatial_trees.greedy_tree.GreedyTree] using the identical `query_knn` call.

=== "Manhattan ($L_1$)"

    ```python exec="on" source="material-block" session="nn-metrics"
    import numpy as np
    from spatial_trees import KdTree

    rng = np.random.default_rng(11)
    pts = rng.normal(size=(1_000, 4))
    qs = rng.normal(size=(16, 4))
    res = KdTree(pts, metric="manhattan").query_knn(qs, k=5)
    print(f"L1 1-NN mean dist={res.distances[:, 0].mean():.4f}")
    ```

=== "Cosine / Angular"

    ```python exec="on" source="material-block" session="nn-metrics"
    from spatial_trees import CoverTree

    res = CoverTree(pts, metric="cosine").query_knn(qs, k=5)
    print(f"angular 1-NN mean dist={res.distances[:, 0].mean():.4f} rad")
    ```

=== "Haversine ($S^2$)"

    ```python exec="on" source="material-block" session="nn-metrics"
    from spatial_trees import GreedyTree

    coords = np.column_stack([rng.uniform(-1.5, 1.5, 1_000), rng.uniform(-3.1, 3.1, 1_000)])
    q_geo = np.column_stack([rng.uniform(-1.5, 1.5, 16), rng.uniform(-3.1, 3.1, 16)])
    res = GreedyTree(coords, metric="haversine").query_knn(q_geo, k=5)
    print(f"haversine 1-NN mean arc={res.distances[:, 0].mean():.4f} rad")
    ```

## Counting and materializing radius neighbors

To count how many reference points fall inside a closed ball $B(q, r) = \{x \in X : d(q, x) \le r\}$ without allocating neighbor lists, call `count_radius`. When the full sparse adjacency graph is needed, `query_radius` (single-tree) and [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph] (dual-tree) return a [RadiusGraph][spatial_trees.types.RadiusGraph] in canonical CSR `(indptr, indices, data)` format.

```python exec="on" source="material-block" session="nn-guide"
counts = tree.count_radius(queries, radius=0.6)
graph = tree.query_radius(queries, radius=0.6)
print(f"total pairs={counts.sum()}, csr nnz={graph.nnz}, row 0 neighbors={len(graph.row(0)[0])}")
```

## Approximate search and box queries

Passing a positive relative tolerance `eps > 0` to `query_knn` on `KdTree`, `SplitTree`, `CoverTree`, or `GreedyTree` prunes any subtree whose distance lower bound cannot improve the current $k$-th neighbor by more than a factor of $1 + \varepsilon$, guaranteeing $d(q, \hat{x}_j) \le (1 + \varepsilon) d(q, x_j^*)$.

```python exec="on" source="material-block" session="nn-guide"
exact = tree.query_knn(queries, k=10)
approx = tree.query_knn(queries, k=10, eps=0.2)
worst_ratio = float(np.max(approx.distances / np.maximum(exact.distances, 1e-15)))
print(f"max distance ratio={worst_ratio:.4f} (bound <= 1.20)")
```

For axis-aligned coordinate windows $[l, u] \subset \mathbb{R}^d$, `KdTree.query_box` and `SplitTree.query_box` (plus `QuadTree.query_box` / `SpatialBTree.query_box` in 2D) return the sorted indices of all enclosed points.

```python exec="on" source="material-block" session="nn-guide"
hits = tree.query_box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
print(f"points inside [-0.5, 0.5]^3: {len(hits)}")
```

## Summary

| Task | Operation | Entry point |
|---|---|---|
| Exact or $(1 + \varepsilon)$ $k$-NN | Single-tree search | `tree.query_knn(queries, k, eps=0.0)` |
| Self / all-pairs $k$-NN | Dual-tree or WSPD search | [dual_knn][spatial_trees.dual_tree.dual_knn] / [Wspd.all_nearest_neighbors][spatial_trees.wspd.Wspd.all_nearest_neighbors] |
| High-D approximate $k$-NN | NN-Descent graph & beam search | [NNDescent](nn_descent.md) / [nn_descent][spatial_trees.nn_descent.nn_descent] |
| Radius neighbor counts | Exact ball count | `tree.count_radius(queries, radius)` |
| $\varepsilon$-ball neighbor graph | CSR adjacency graph | `tree.query_radius` / [dual_radius_graph][spatial_trees.dual_tree.dual_radius_graph] |
| Axis-aligned box range | Orthogonal window | `KdTree.query_box` / `SplitTree.query_box` / `QuadTree.query_box` / `SpatialBTree.query_box` |
