# Dynamic Spatial Culling & Coverage

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/btree.rs" title="Rust module spatial_trees_core::{btree,segment_tree}"><span class="mt-badge-key">rust</span><span class="mt-badge-val">btree·segment_tree</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/btree (31.5 KB gz)"><span class="mt-badge-key">wasm/btree</span><span class="mt-badge-val">31.5 KB gz</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/segment-tree (44.4 KB gz)"><span class="mt-badge-key">wasm/segment-tree</span><span class="mt-badge-val">44.4 KB gz</span></a>
</p>

Interactive map viewers, autonomous drone fleets, and 2D physics broad phases face two recurring geometric queries as objects move across a plane. First, a panning camera or radar *viewport* must retrieve only the active entities inside an axis-aligned rectangle without rebuilding a static index from scratch on every frame. Second, when each active entity projects a rectangular sensor or map-tile *footprint*, reporting the true ground area covered requires solving [Klee's measure problem](https://en.wikipedia.org/wiki/Klee%27s_measure_problem)—deduplicating arbitrary multi-way overlaps rather than summing individual box areas.

```python exec="on" html="1" session="cull-intro"
# markdown-exec: hide
# Conceptual 2-panel domain illustration: moving drone fleet culling + Klee footprint union.
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Dynamic viewport culling of moving sensors beside overlapping footprint union area" '
    'viewBox="0 0 680 192" width="680" height="192" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    # Left panel: Viewport culling
    '<rect x="10" y="8" width="322" height="176" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    '<text x="171" y="25" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="11" font-weight="700" fill="#0f172a">1. Live Viewport Culling (SpatialBTree)</text>',
    '<text x="171" y="38" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="8.8" fill="#64748b">Stream moves via remove + insert · exact Morton box scan</text>',
    # Faint Z-order grid inside left panel
    '<g stroke="#e2e8f0" stroke-width="0.9">'
    '<line x1="171" y1="48" x2="171" y2="174"/>'
    '<line x1="24" y1="111" x2="318" y2="111"/>'
    '<line x1="97" y1="48" x2="97" y2="174"/>'
    '<line x1="245" y1="48" x2="245" y2="174"/>'
    "</g>",
    # Active viewport box
    '<rect x="116" y="70" width="136" height="76" rx="4" '
    'fill="#dc2626" fill-opacity="0.09" stroke="#dc2626" stroke-width="1.8" '
    'stroke-dasharray="5 3"/>',
    '<text x="122" y="82" font-family="Inter,system-ui,sans-serif" '
    'font-size="8.5" font-weight="700" fill="#dc2626">Viewport box</text>',
    # Motion trails + culled vs visible drones
    '<line x1="48" y1="68" x2="66" y2="62" stroke="#94a3b8" stroke-width="1.2"/>'
    '<circle cx="66" cy="62" r="3.4" fill="#94a3b8"/>'
    '<line x1="56" y1="146" x2="82" y2="152" stroke="#94a3b8" stroke-width="1.2"/>'
    '<circle cx="82" cy="152" r="3.4" fill="#94a3b8"/>'
    '<line x1="290" y1="68" x2="278" y2="90" stroke="#94a3b8" stroke-width="1.2"/>'
    '<circle cx="278" cy="90" r="3.4" fill="#94a3b8"/>'
    '<circle cx="294" cy="154" r="3.4" fill="#94a3b8"/>'
    # Visible hits inside viewport (with trails entering or moving inside)
    '<line x1="100" y1="106" x2="136" y2="104" stroke="#dc2626" stroke-width="1.3" opacity="0.6"/>'
    '<circle cx="136" cy="104" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.0"/>'
    '<line x1="176" y1="128" x2="196" y2="112" stroke="#dc2626" stroke-width="1.3" opacity="0.6"/>'
    '<circle cx="196" cy="112" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.0"/>'
    '<line x1="224" y1="92" x2="232" y2="128" stroke="#dc2626" stroke-width="1.3" opacity="0.6"/>'
    '<circle cx="232" cy="128" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.0"/>'
    '<circle cx="158" cy="130" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.0"/>',
    # Right panel: Overlapping footprints -> exact union
    '<rect x="348" y="8" width="322" height="176" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    '<text x="509" y="25" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="11" font-weight="700" fill="#0f172a">2. Exact Union Coverage (SegmentTree)</text>',
    '<text x="509" y="38" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="8.8" fill="#64748b">O(n log n) sweep line · deduplicated area &amp; perimeter</text>',
    # Overlapping footprints
    '<rect x="394" y="66" width="96" height="62" fill="#0d9488" fill-opacity="0.22" '
    'stroke="#0d9488" stroke-width="1.4"/>',
    '<rect x="454" y="92" width="102" height="58" fill="#0d9488" fill-opacity="0.22" '
    'stroke="#0d9488" stroke-width="1.4"/>',
    '<rect x="524" y="60" width="92" height="68" fill="#0d9488" fill-opacity="0.22" '
    'stroke="#0d9488" stroke-width="1.4"/>',
    # Highlighted overlap zones
    '<rect x="454" y="92" width="36" height="36" fill="#f59e0b" fill-opacity="0.34"/>',
    '<rect x="524" y="92" width="32" height="36" fill="#f59e0b" fill-opacity="0.34"/>',
    # Sweep-line cursor
    '<line x1="502" y1="50" x2="502" y2="164" stroke="#dc2626" stroke-width="1.5" '
    'stroke-dasharray="4 2"/>',
    '<text x="507" y="164" font-family="Inter,system-ui,sans-serif" '
    'font-size="8.5" font-weight="600" fill="#dc2626">sweep line x</text>',
    '<text x="472" y="113" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="7.8" font-weight="600" fill="#92400e">overlap</text>',
    "</svg>",
]
print("".join(svg))
```

Pairing [SpatialBTree][spatial_trees.btree.SpatialBTree] (a Morton-keyed arena B-tree supporting live `insert`, `remove`, and exact batch `query_box`) with [union_area_2d][spatial_trees.segment_tree.union_area_2d] and [union_perimeter_2d][spatial_trees.segment_tree.union_perimeter_2d] solves both problems natively in Rust without static tree rebuilds or raster approximation errors.

## Morton indexing and Klee's sweep line

A [SpatialBTree][spatial_trees.btree.SpatialBTree] quantizes planar coordinates $(x, y)$ within domain bounds $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$ onto 32-bit integers $(u, v)$ and interleaves their bits into a 64-bit Morton (Z-order) key $z(u, v) \in [0, 2^{64})$. Point insertions and deletions touch $O(\log_B n)$ cache-line-sized B-tree nodes, and `query_box` decomposes any axis-aligned query rectangle into Morton key ranges scanned directly across the leaf layer.

For $n$ axis-aligned sensor footprints $R_i = [x_{i,0}, x_{i,1}] \times [y_{i,0}, y_{i,1}]$, sweeping a vertical line across sorted $x$-events while maintaining active $y$-interval coverage counts in an iterative [SegmentTree][spatial_trees.segment_tree.SegmentTree] evaluates both exact geometric measures in $O(n \log n)$ time:

$$
\mu\!\left(\bigcup_{i=1}^{n} R_i\right) = \sum_{k} (x_{k+1} - x_k)\, L_y(x_k),
\qquad
\mathcal{P}\!\left(\bigcup_{i=1}^{n} R_i\right) = \sum_{k} \bigl(\lvert \Delta L_y(x_k) \rvert + 2(x_{k+1} - x_k)\, c_y(x_k)\bigr),
$$

where $L_y(x_k)$ is the covered vertical length and $c_y(x_k)$ is the number of disjoint vertical intervals active on slab $[x_k, x_{k+1})$.

## Step-by-step implementation

A simulated fleet of $n = 140$ planar sensors operates over $[0, 100]^2$, each projecting a rectangular coverage tile centered on its current location.

```python exec="on" source="material-block" session="cull"
import numpy as np
from spatial_trees import SpatialBTree, union_area_2d, union_perimeter_2d

rng = np.random.default_rng(31)
n = 140
pos0 = np.ascontiguousarray(rng.uniform(5.0, 95.0, size=(n, 2)), dtype=np.float64)
domain = (0.0, 0.0, 100.0, 100.0)
index = SpatialBTree(pos0, bounds=domain, order=32)
```

When a subset of 35 sensors moves to new coordinates, `remove` and `insert` update the B-tree in place before `query_box` culls all active units inside the current viewport.

```python exec="on" source="material-block" session="cull"
moved = rng.choice(n, size=35, replace=False).astype(np.int64)
delta = rng.normal(0.0, 6.0, size=(len(moved), 2))
pos_new = np.clip(pos0[moved] + delta, 4.0, 96.0)

index.remove(moved)
new_ids = index.insert(pos_new)

vp_lo = np.array([28.0, 24.0])
vp_hi = np.array([72.0, 70.0])
visible_ids = index.query_box(vp_lo, vp_hi)
print(f"updated {len(moved)} sensors in place; {len(visible_ids)} visible in viewport")
```

Converting the visible sensors into `[x0, y0, x1, y1]` sensor footprints lets [union_area_2d][spatial_trees.segment_tree.union_area_2d] and [union_perimeter_2d][spatial_trees.segment_tree.union_perimeter_2d] measure exact deduplicated ground coverage and compare it against the naive sum of box areas.

```python exec="on" source="material-block" session="cull"
active_ids, active_pts = index.active_points()
id_to_row = {int(pid): row for row, pid in enumerate(active_ids)}
vis_pts = active_pts[[id_to_row[int(pid)] for pid in visible_ids]]

half = np.array([5.5, 4.5])
rects = np.ascontiguousarray(np.hstack([vis_pts - half, vis_pts + half]), dtype=np.float64)
exact_area = union_area_2d(rects)
exact_perim = union_perimeter_2d(rects)
raw_area = float(np.sum((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])))
print(
    f"union area={exact_area:.1f} vs raw sum={raw_area:.1f} (overlap={100 * (1 - exact_area / raw_area):.1f}%)"
)
print(f"union perimeter={exact_perim:.1f}")
```

The figure below displays the updated fleet with motion trails and exact viewport hits beside the overlapping footprints of the visible sensors.

```python exec="on" html="1" session="cull"
# markdown-exec: hide
vis_set = {int(pid) for pid in visible_ids}
scale = 2.04


def _px(x: float, ox: float) -> float:
    return ox + 38.0 + x * scale


def _py(y: float) -> float:
    return 244.0 - y * scale


parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Dynamic SpatialBTree viewport culling beside exact Klee union coverage of visible footprints" '
    'viewBox="0 0 600 264" width="600" height="264" '
    'style="max-width:100%;height:auto;display:block;margin:0.6rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    '<rect x="12" y="10" width="280" height="244" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    '<text x="152" y="28" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    f'font-size="11.2" font-weight="600" fill="#0f172a">Viewport hits ({len(visible_ids)} / {n})</text>',
    '<rect x="308" y="10" width="280" height="244" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    '<text x="448" y="28" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    f'font-size="11.2" font-weight="600" fill="#0f172a">Coverage: area {exact_area:.0f}, perim {exact_perim:.0f}</text>',
    '<text x="300" y="136" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="16" fill="#64748b">→</text>',
]

# Left panel: viewport rectangle + motion trails + active points
vx0, vy0 = _px(float(vp_lo[0]), 12.0), _py(float(vp_hi[1]))
vw, vh = float(vp_hi[0] - vp_lo[0]) * scale, float(vp_hi[1] - vp_lo[1]) * scale
parts.append(
    f'<rect x="{vx0:.1f}" y="{vy0:.1f}" width="{vw:.1f}" height="{vh:.1f}" rx="3" '
    'fill="#dc2626" fill-opacity="0.08" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4 2"/>'
)
for old_idx, new_p in zip(moved, pos_new, strict=True):
    op = pos0[int(old_idx)]
    parts.append(
        f'<line x1="{_px(float(op[0]), 12.0):.1f}" y1="{_py(float(op[1])):.1f}" '
        f'x2="{_px(float(new_p[0]), 12.0):.1f}" y2="{_py(float(new_p[1])):.1f}" '
        'stroke="#64748b" stroke-width="0.9" opacity="0.5"/>'
    )
for pid, pt in zip(active_ids, active_pts, strict=True):
    hit = int(pid) in vis_set
    col = "#dc2626" if hit else "#94a3b8"
    rad = "3.1" if hit else "2.1"
    parts.append(
        f'<circle cx="{_px(float(pt[0]), 12.0):.1f}" cy="{_py(float(pt[1])):.1f}" '
        f'r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="0.5"/>'
    )

# Right panel: visible footprints inside zoomed viewport frame
rx0, ry0 = _px(float(vp_lo[0]), 308.0), _py(float(vp_hi[1]))
parts.append(
    f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{vw:.1f}" height="{vh:.1f}" rx="3" '
    'fill="none" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="3 2"/>'
)
for r in rects:
    x_l = _px(float(r[0]), 308.0)
    y_t = _py(float(r[3]))
    w_r = float(r[2] - r[0]) * scale
    h_r = float(r[3] - r[1]) * scale
    parts.append(
        f'<rect x="{x_l:.1f}" y="{y_t:.1f}" width="{w_r:.1f}" height="{h_r:.1f}" '
        'fill="#0d9488" fill-opacity="0.18" stroke="#0d9488" stroke-width="0.8"/>'
    )
for pt in vis_pts:
    parts.append(
        f'<circle cx="{_px(float(pt[0]), 308.0):.1f}" cy="{_py(float(pt[1])):.1f}" '
        'r="2.0" fill="#0f172a" opacity="0.7"/>'
    )
parts.append("</svg>")
print("".join(parts))
```

## Scaling vs. static rebuilds & NumPy scans

When 200 entities move per frame and 200 viewport rectangles are queried across $n = 2{,}000$ to $50{,}000$ planar points, updating a [SpatialBTree][spatial_trees.btree.SpatialBTree] in place avoids rebuilding a static `scipy.cKDTree` or scanning the full NumPy array every frame[^env].

```python exec="on" html="1" session="cull-bench"
# markdown-exec: hide
import importlib
import docs._bench_charts as _bc

importlib.reload(_bc)
from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

data = load_results("applications")
c_rows = data["spatial_culling"]
ns = [r["n"] for r in c_rows]
cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in ns]
t_rows = [
    {"group": "spatial-trees (in-place update + batch box query, 1T)"},
    {
        "label": "SpatialBTree (order=16)",
        "lib_key": "spatial_btree_b16",
        "values": {f"n{r['n']}": r["sbt16_ms"] for r in c_rows},
    },
    {
        "label": "SpatialBTree (order=32)",
        "lib_key": "spatial_btree_b32",
        "values": {f"n{r['n']}": r["sbt32_ms"] for r in c_rows},
        "tips": {
            f"n{r['n']}": (
                f"{r['sbt32_ms']:.2f} ms "
                f"({r['ckdtree_rebuild_ms'] / r['sbt32_ms']:.1f}× vs. cKDTree rebuild)"
            )
            for r in c_rows
        },
    },
    {"group": "Static rebuild & linear scan baselines (1T)"},
    {
        "label": "scipy.cKDTree rebuild + box",
        "lib_key": "ckdtree_rebuild",
        "values": {f"n{r['n']}": r["ckdtree_rebuild_ms"] for r in c_rows},
    },
    {
        "label": "NumPy 2D boolean mask",
        "lib_key": "numpy_mask",
        "values": {f"n{r['n']}": r["numpy_mask_ms"] for r in c_rows},
    },
]
print(
    render_heat_table(
        row_header="Index",
        columns=cols,
        rows=t_rows,
        orient="cols",
        col_unit="ms",
        ref_row_idx=2,
        ref_label="scipy.cKDTree rebuild",
        unit="ms (200 moves + 200 boxes, 1T)",
        footnote="Exact hit counts verified across all four methods on [0, 100]².",
    )
)
print(
    render_scaling_chart(
        "Dynamic 2D Culling — 200 Live Moves + 200 Viewport Box Queries (1T)",
        [f"n={v:,}" for v in ns],
        [
            ("spatial_btree_b16", [r["sbt16_ms"] for r in c_rows]),
            ("spatial_btree_b32", [r["sbt32_ms"] for r in c_rows]),
            ("ckdtree_rebuild", [r["ckdtree_rebuild_ms"] for r in c_rows]),
            ("numpy_mask", [r["numpy_mask_ms"] for r in c_rows]),
        ],
        x_title="Number of tracked planar points n",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=200,
    )
)
```

At $n = 50{,}000$, `SpatialBTree(order=32)` processes 200 live moves and 200 exact viewport queries in **1.63 ms** versus **13.5 ms** to rebuild and query `scipy.cKDTree` (**8.3×** faster) and **12.1 ms** for vectorized NumPy masking (**7.4×** faster). For Klee's sweep line over overlapping footprints, `union_area_2d` finishes 50,000 rectangles in **58.4 ms** and `union_perimeter_2d` in **124.0 ms**.

??? info "Klee 2D union scaling & reproduction"
    ```python exec="on" html="1" session="cull-bench"
    # markdown-exec: hide
    k_rows = data["klee_coverage"]
    k_cols = [{"key": f"n{r['n']}", "label": f"n = {r['n']:,}", "swatch": False} for r in k_rows]
    kt_rows = [
        {
            "label": "union_area_2d",
            "lib_key": "segtree",
            "values": {f"n{r['n']}": r["area_ms"] for r in k_rows},
        },
        {
            "label": "union_perimeter_2d",
            "lib_key": "ivtree",
            "values": {f"n{r['n']}": r["perimeter_ms"] for r in k_rows},
        },
    ]
    print(
        render_heat_table(
            row_header="Sweep Operation",
            columns=k_cols,
            rows=kt_rows,
            orient="cols",
            col_unit="ms",
            unit="ms (1T, f64)",
            footnote="Exact O(n log n) SegmentTree sweep over random overlapping rectangles; reproduce via `just bench-data apps`.",
        )
    )
    ```

## Related dynamic & interval workflows

The same ordered-tree primitives extend directly to 1D broad-phase collision culling and Hilbert locality sorting.

=== "Sweep-and-prune (`IntervalTree`)"

    Projecting 2D bounding boxes onto the $x$-axis and indexing those intervals in [IntervalTree][spatial_trees.segment_tree.IntervalTree] retrieves all overlapping candidate pairs in $O(\log n + m)$ time.

    ```python exec="on" source="material-block" session="cull"
    from spatial_trees import IntervalTree

    x_intervals = rects[:, [0, 2]]
    iv = IntervalTree(x_intervals)
    cand = iv.query_overlap(float(x_intervals[0, 0]), float(x_intervals[0, 1]))
    print(f"x-axis broad-phase candidates for sensor 0: {len(cand)} / {len(rects)}")
    ```

=== "Hilbert curve batch sorting (`hilbert_encode`)"

    For static tile rendering or spatial database partitioning, [hilbert_encode][spatial_trees.btree.hilbert_encode] orders 2D grid cells with tighter spatial continuity than Morton Z-order.

    ```python exec="on" source="material-block" session="cull"
    from spatial_trees import hilbert_encode, morton_encode

    grid_xy = np.clip((active_pts * 10.0).astype(np.int64), 0, 1023)
    h_keys = hilbert_encode(grid_xy, bits=10)
    m_keys = morton_encode(grid_xy)
    print(f"encoded {len(h_keys)} Hilbert keys and {len(m_keys)} Morton keys")
    ```

=== "Order-statistic partitioning (`BTree`)"

    Indexing 1D priorities or $x$-coordinates in [BTree][spatial_trees.btree.BTree] answers exact rank, quantile (`select`), and range-count queries in $O(\log_B n)$ time.

    ```python exec="on" source="material-block" session="cull"
    from spatial_trees import BTree

    bt = BTree(active_pts[:, 0])
    q25, q75 = bt.select(len(bt) // 4)[0], bt.select(3 * len(bt) // 4)[0]
    print(f"interquartile x-span: [{q25:.1f}, {q75:.1f}], count={bt.count_range(q25, q75)}")
    ```

## Practical caveats

- `SpatialBTree` requires fixed domain `bounds` for 64-bit Morton quantization; if coordinates expand far outside the initial domain, construct a new index with wider bounds.
- When the dataset is static (no live insertions or deletions), [QuadTree.query_box][spatial_trees.quadtree.QuadTree.query_box] and [KdTree.query_box][spatial_trees.kdtree.KdTree.query_box] avoid Morton range splitting and remain slightly faster on pure read-only batches.
- `union_area_2d` and `union_perimeter_2d` operate on axis-aligned rectangles; rotated polygons require polygonal clipping libraries such as Shapely.

[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, SciPy, Rust `--release`, single-threaded `float64` (`just bench-data apps`).
