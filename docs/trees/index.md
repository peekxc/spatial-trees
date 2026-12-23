---
hide:
  - toc
---

# Trees

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core/src" title="Rust module spatial_trees_core"><span class="mt-badge-key">rust</span><span class="mt-badge-val">core</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/* (21.8–59.5 KB gz)"><span class="mt-badge-key">wasm/*</span><span class="mt-badge-val">21.8–59.5 KB gz</span></a>
</p>

The matrix below summarizes practical dimensionality, metric compatibility, dynamic updates, dual-tree support, supported queries, and vEB compaction across every tree index in `spatial_trees`.

| Tree                                                   |    Dim     |     Metric      |              Dyn               |             Dual              |            $k$-NN             |      $\varepsilon$-Ball       |             Range             |              vEB              |
| :----------------------------------------------------- | :--------: | :-------------: | :----------------------------: | :---------------------------: | :---------------------------: | :---------------------------: | :---------------------------: | :---------------------------: |
| [KdTree][spatial_trees.kdtree.KdTree]                   | $d \le 16$ | $\mathcal{L}_p$ |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> |
| [CoverTree][spatial_trees.covertree.CoverTree]          | low $d_D$  |  $\mathcal{M}$  | <span class="mt-yes">✓</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  |
| [GreedyTree][spatial_trees.greedy_tree.GreedyTree]      | low $d_D$  |  $\mathcal{M}$  |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> |
| [SplitTree][spatial_trees.split_tree.SplitTree]         | $d \le 12$ | $\mathcal{L}_p$ |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> |
| [QuadTree][spatial_trees.quadtree.QuadTree]             |  $d = 2$   | $\mathcal{L}_2$ |  <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [SpatialBTree][spatial_trees.btree.SpatialBTree]        |  $d = 2$   | $\mathcal{B}_2$ | <span class="mt-yes">✓</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [BTree][spatial_trees.btree.BTree]                      |  $d = 1$   |      $\le$      | <span class="mt-yes">✓</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [SegmentTree][spatial_trees.segment_tree.SegmentTree]   |  $d = 1$   |    $\oplus$     | <span class="mt-part">~</span> | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |
| [IntervalTree][spatial_trees.segment_tree.IntervalTree] |  $d = 1$   |      $\le$      |  <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-no">✗</span>  | <span class="mt-yes">✓</span> | <span class="mt-no">✗</span>  |


**Legend**

- **Dim**: ambient dimension $d$, or intrinsic [doubling dimension](https://en.wikipedia.org/wiki/Doubling_space) $d_D$.
- **Metric**: $\mathcal{L}_p$ coordinate Minkowski norms ($L_1, L_2, L_\infty, L_p$); $\mathcal{L}_2$ planar Euclidean; $\mathcal{M}$ arbitrary metric space (including angular/cosine, haversine, Hamming, Canberra, Jaccard, Jensen–Shannon, Hellinger, and precomputed matrices); $\mathcal{B}_2$ planar axis-aligned boxes over Morton keys; $\le$ totally ordered 1D keys or intervals; $\oplus$ associative monoid on fixed-length index arrays.
- **Dyn**: <span class="mt-yes">✓</span> dynamic `insert`/`remove`; <span class="mt-part">~</span> in-place point and lazy range updates on fixed length $n$; <span class="mt-no">✗</span> static after build.
- **Dual**: implements `MetricTree` for [dual-tree](../algorithms/dual_tree.md) $k$-NN, radius graphs, and [MST](../algorithms/mst.md).
- **Range**: axis-aligned box queries (`query_box`), 1D key range scans (`range_scan`), index range folds (`query`), or interval overlap/stabbing (`query_overlap`, `stab`).
- **vEB**: supports $O(n)$ cache-oblivious [van Emde Boas](../glossary.md#veb-layout) compaction (`layout="veb"`, see [Arena memory layouts](#arena-memory-layouts)).

??? info "Strengths, weaknesses, and selection notes"
    - **[KdTree](kdtree.md)**: Fastest option for low-to-moderate Euclidean/$L_p$ point clouds ($d \le 16$) and Dual-Tree Borůvka MST; degrades in high ambient dimension and cannot index non-$L_p$ or precomputed spaces.
    - **[CoverTree](covertree.md)**: Scales with intrinsic doubling dimension $d_D$ rather than ambient $d$, supports dynamic updates, and indexes cosine or precomputed distance matrices; higher constant overhead than `KdTree` in 2D/3D.
    - **[GreedyTree](greedy_tree.md)**: Minimal $2n - 1$ binary ball tree reusing parent center distances on left descents; directly exposes exact greedy permutations, nested $r$-nets (`prefix_net` / `net_at_radius`), and $(1 + \varepsilon)$-approximate search.
    - **[SplitTree](split_tree.md)**: Worst-case $O(d n \log n)$ fair-split tree bisecting each node's longest AABB side; exposes exact per-node `enclosing_radius` and backs linear-size [well-separated pair decompositions](../algorithms/wspd.md) for closest pairs, $t$-spanners, approximate diameter, and approximate/exact MST.
    - **[QuadTree](quadtree.md)**: Unifies exact 2D box/$k$-NN/radius/MST queries with $O(n \log n)$ order-0, order-2, and custom [Barnes-Hut kernel sums](../algorithms/kernel_sums.md); restricted to $\mathbb{R}^2$.
    - **[SpatialBTree](btree.md)**: Maintains strict B-tree balance under streaming 2D insertions/removals with exact `query_box` scans via Morton sub-box splitting; requires a bounding domain and does not support $k$-NN or MST.
    - **[BTree](btree.md)**: Cache-friendly high-fanout 1D index with exact $O(\log_B n)$ order statistics (`rank`, `select`, `predecessor`, `successor`, `count_range`) and single or batched `range_scan`.
    - **[SegmentTree](segment_tree.md)**: Flat $2 \cdot \text{cap}$ binary heap unifying D. T. Lee's $2m - 1$ elementary-interval skeleton (closed/open/point `stab`, `stab_count`, `measure`, `n_components`, semi-dynamic `insert`/`remove`, 2D Klee area/perimeter) with Al.Cash associative folds, lazy `range_add`/`range_assign`, and $O(\log N)$ tree-descent search.
    - **[IntervalTree](interval_tree.md)**: Centered $O(m)$-space tree storing each closed interval $[a_k, b_k]$ once for $O(\log m + k)$ stabbing, overlap, and 1D cover-pullback membership (`interval_points`).

## Arena memory layouts

Static binary trees ([KdTree](kdtree.md), [SplitTree](split_tree.md), and [GreedyTree](greedy_tree.md)) store all nodes in a single flat arena array without heap pointers. Choosing `layout="dfs"`, `"bfs"`, or `"veb"` (or calling `.compact(...)`) permutes node indices in $O(n)$ time without changing tree topology or query outputs: **DFS** keeps each subtree contiguous in build order, **BFS** packs each level contiguously (causing stride to double with depth), and **vEB** recursively splits the tree at half-height so every top and bottom sub-block occupies a contiguous cache-friendly slice.

```python exec="on" html="1" session="arena-layouts"
# Compute exact node arena indices for a 15-node complete binary tree (heap pos 0..14)
def _dfs_ids():
    out = [0] * 15
    c = 0

    def visit(u):
        nonlocal c
        out[u] = c
        c += 1
        if 2 * u + 1 < 15:
            visit(2 * u + 1)
            visit(2 * u + 2)

    visit(0)
    return out


def _bfs_ids():
    return list(range(15))


def _veb_ids():
    # Top subtree {0,1,2} -> 0..2; four bottom 3-node subtrees -> 3..5, 6..8, 9..11, 12..14
    order = [0, 1, 2, 3, 7, 8, 4, 9, 10, 5, 11, 12, 6, 13, 14]
    out = [0] * 15
    for idx, heap_u in enumerate(order):
        out[heap_u] = idx
    return out


panels = [
    ("DFS (pre-order)", "Subtrees contiguous; right branch jumps", _dfs_ids(), False),
    ("BFS (level-order)", "Levels contiguous; stride doubles per depth", _bfs_ids(), False),
    ("vEB (van Emde Boas)", "Recursive half-height cache sub-blocks", _veb_ids(), True),
]

# Highlight root -> right -> left -> right (heap indices 0, 2, 5, 12)
path_heap = [0, 2, 5, 12]
path_set = set(path_heap)
path_edges = {(0, 2), (2, 5), (5, 12)}

W, H = 760, 266
pw, gap, ox0 = 236, 14, 12
parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'role="img" aria-label="Comparison of DFS, BFS, and van Emde Boas binary tree arena memory layouts" '
    'style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">',
    f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8" fill="#ffffff" stroke="#d8dee9"/>',
]

# Relative (x, y) coordinates for heap positions 0..14 inside a panel of width pw
rel_pos = {}
ys = [58, 92, 126, 160]
for u in range(15):
    d = (u + 1).bit_length() - 1
    k = u - ((1 << d) - 1)
    slots = 1 << d
    rx = 16 + (pw - 32) * (k + 0.5) / slots
    rel_pos[u] = (rx, ys[d])

for pi, (title, sub, ids, show_veb_blocks) in enumerate(panels):
    ox = ox0 + pi * (pw + gap)
    parts.append(
        f'<rect x="{ox}" y="10" width="{pw}" height="{H - 20}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    parts.append(
        f'<text x="{ox + pw / 2:.1f}" y="28" font-size="10.5" font-weight="600" fill="#0f172a" text-anchor="middle">{title}</text>'
    )
    parts.append(
        f'<text x="{ox + pw / 2:.1f}" y="41" font-size="8.2" fill="#64748b" text-anchor="middle">{sub}</text>'
    )

    if show_veb_blocks:
        # Subtle rounded boxes highlighting the 5 contiguous 3-node vEB blocks
        tx, ty = ox + rel_pos[0][0], rel_pos[0][1]
        parts.append(
            f'<rect x="{ox + 44:.1f}" y="46" width="{pw - 88:.1f}" height="58" rx="6" fill="rgba(99,102,241,0.08)" stroke="#818cf8" stroke-dasharray="3,2" stroke-width="1"/>'
        )
        for bi, b_root in enumerate((3, 4, 5, 6)):
            bx = ox + rel_pos[b_root][0]
            col = "rgba(13,148,136,0.10)" if bi % 2 == 0 else "rgba(37,99,235,0.08)"
            sc = "#14b8a6" if bi % 2 == 0 else "#60a5fa"
            parts.append(
                f'<rect x="{bx - 24:.1f}" y="114" width="48" height="58" rx="5" fill="{col}" stroke="{sc}" stroke-dasharray="3,2" stroke-width="1"/>'
            )

    # Tree edges
    for u in range(7):
        x1, y1 = ox + rel_pos[u][0], rel_pos[u][1]
        for v in (2 * u + 1, 2 * u + 2):
            x2, y2 = ox + rel_pos[v][0], rel_pos[v][1]
            on_path = (u, v) in path_edges
            col = "#dc2626" if on_path else "#94a3b8"
            lw = "2.0" if on_path else "1.1"
            parts.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{lw}"/>'
            )

    # Tree nodes labeled by arena index
    for u in range(15):
        cx, cy = ox + rel_pos[u][0], rel_pos[u][1]
        on_path = u in path_set
        fill = "#dc2626" if on_path else "#ffffff"
        stroke = "#991b1b" if on_path else "#64748b"
        tcol = "#ffffff" if on_path else "#1e293b"
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 3.0:.1f}" font-size="8" font-weight="600" fill="{tcol}" text-anchor="middle">{ids[u]}</text>'
        )

    # Contiguous 1D arena memory strip beneath the tree
    strip_y = 204
    cell_w = (pw - 20) / 15.0
    strip_x0 = ox + 10
    path_arena = [ids[u] for u in path_heap]
    path_arena_set = set(path_arena)
    parts.append(
        f'<text x="{strip_x0:.1f}" y="{strip_y - 22}" font-size="8" fill="#64748b">arena[0..14] · path: {" → ".join(map(str, path_arena))}</text>'
    )

    # Jump arcs connecting consecutive path indices in memory
    for k in range(len(path_arena) - 1):
        a, b = path_arena[k], path_arena[k + 1]
        ax = strip_x0 + (a + 0.5) * cell_w
        bx = strip_x0 + (b + 0.5) * cell_w
        arc_h = 8 + min(10, abs(b - a) * 1.1)
        parts.append(
            f'<path d="M {ax:.1f} {strip_y} Q {(ax + bx) / 2:.1f} {strip_y - arc_h:.1f} {bx:.1f} {strip_y}" '
            'fill="none" stroke="#dc2626" stroke-width="1.2" opacity="0.8"/>'
        )

    for idx in range(15):
        cx0 = strip_x0 + idx * cell_w
        hi = idx in path_arena_set
        if show_veb_blocks:
            blk = idx // 3
            bg = (
                "#dc2626"
                if hi
                else ("#eef2ff" if blk == 0 else ("#f0fdfa" if blk % 2 == 1 else "#eff6ff"))
            )
        else:
            bg = "#dc2626" if hi else "#ffffff"
        tc = "#ffffff" if hi else "#334155"
        parts.append(
            f'<rect x="{cx0:.1f}" y="{strip_y}" width="{cell_w:.1f}" height="20" fill="{bg}" stroke="#cbd5e1" stroke-width="0.9"/>'
        )
        parts.append(
            f'<text x="{cx0 + cell_w / 2:.1f}" y="{strip_y + 13:.1f}" font-size="7.5" font-weight="600" fill="{tc}" text-anchor="middle">{idx}</text>'
        )

    # Block bracket legend for vEB
    if show_veb_blocks:
        parts.append(
            f'<text x="{ox + pw / 2:.1f}" y="{strip_y + 34}" font-size="7.8" fill="#4338ca" text-anchor="middle">Top [0..2] + 4 contiguous 3-node sub-blocks</text>'
        )
    elif pi == 0:
        parts.append(
            f'<text x="{ox + pw / 2:.1f}" y="{strip_y + 34}" font-size="7.8" fill="#64748b" text-anchor="middle">Left subtree [1..7], right subtree [8..14]</text>'
        )
    else:
        parts.append(
            f'<text x="{ox + pw / 2:.1f}" y="{strip_y + 34}" font-size="7.8" fill="#64748b" text-anchor="middle">Levels [0], [1..2], [3..6], [7..14]</text>'
        )

parts.append("</svg>")
print("".join(parts))  # markdown-exec: hide
```

In practice, query latency depends on both the arena layout and `leaf_size`. Because each `KdTree` node is compact (48 bytes), trees of moderate size fit largely in L2 cache so `dfs`, `bfs`, and `veb` stay within a few percent of one another, while choosing `leaf_size` between 16 and 32 minimizes traversal overhead on 64,000 3D points (2,000 queries, $k = 10$, single-threaded).

```python exec="on" html="1" session="arena-layout-bench"
# markdown-exec: hide
import importlib

import docs._bench_charts as _bc
import docs._prox_views as _pv

importlib.reload(_bc)
importlib.reload(_pv)

print(_pv.render_layout_leaf_primary())
```
