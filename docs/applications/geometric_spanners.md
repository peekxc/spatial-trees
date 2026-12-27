# Geometric Network Spanners

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/wspd.rs" title="Rust module spatial_trees_core::wspd"><span class="mt-badge-key">rust</span><span class="mt-badge-val">wspd</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/wspd (57.6 KB gz)"><span class="mt-badge-key">wasm/wspd</span><span class="mt-badge-val">57.6 KB gz</span></a>
</p>

Designing a wireless radio relay network, fiber-optic grid, or sensor backbone over $n$ geographic stations requires balancing two competing costs. Connecting every pair of stations minimizes routing distance but requires $\binom{n}{2}$ links—creating prohibitive hardware cost and wireless channel interference—while connecting stations with a minimum spanning tree uses only $n - 1$ links but can force arbitrarily long detours between physically adjacent stations across a bay or valley.

```python exec="on" html="1" session="span-intro"
# markdown-exec: hide
# Conceptual 3-panel domain illustration: coastal radio relay towers across a bay.
towers = [
    (36, 54),
    (22, 82),
    (24, 118),
    (50, 146),
    (96, 154),
    (142, 146),
    (168, 118),
    (170, 82),
    (156, 54),
]
mst_edges = [(i, i + 1) for i in range(len(towers) - 1)]
spanner_extra = [(0, 8), (1, 7), (2, 6), (0, 2), (6, 8)]


def _bay_panel(ox: float, title: str, subtitle: str, mode: str) -> list[str]:
    out = [
        f'<rect x="{ox:.1f}" y="8" width="212" height="174" rx="7" '
        'fill="#f8fafc" stroke="#e2e8f0"/>',
        f'<text x="{ox + 106:.1f}" y="25" text-anchor="middle" '
        'font-family="Inter,system-ui,sans-serif" font-size="10.8" '
        f'font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="{ox + 106:.1f}" y="38" text-anchor="middle" '
        'font-family="Inter,system-ui,sans-serif" font-size="8.8" '
        f'fill="#64748b">{subtitle}</text>',
        f'<path d="M {ox + 58:.1f},44 Q {ox + 106:.1f},54 {ox + 154:.1f},44 '
        f'L {ox + 148:.1f},112 Q {ox + 106:.1f},136 {ox + 64:.1f},112 Z" '
        'fill="#e0f2fe" opacity="0.72"/>',
    ]
    pts_x = [ox + 10 + x for x, _ in towers]
    pts_y = [12 + y for _, y in towers]

    if mode == "complete":
        for i in range(len(towers)):
            for j in range(i + 1, len(towers)):
                out.append(
                    f'<line x1="{pts_x[i]:.1f}" y1="{pts_y[i]:.1f}" '
                    f'x2="{pts_x[j]:.1f}" y2="{pts_y[j]:.1f}" '
                    'stroke="#94a3b8" stroke-width="0.9" opacity="0.48"/>'
                )
        out.append(
            f'<line x1="{pts_x[0]:.1f}" y1="{pts_y[0]:.1f}" '
            f'x2="{pts_x[8]:.1f}" y2="{pts_y[8]:.1f}" '
            'stroke="#2563eb" stroke-width="2.2"/>'
        )
    elif mode == "mst":
        for i, j in mst_edges:
            out.append(
                f'<line x1="{pts_x[i]:.1f}" y1="{pts_y[i]:.1f}" '
                f'x2="{pts_x[j]:.1f}" y2="{pts_y[j]:.1f}" '
                'stroke="#dc2626" stroke-width="2.1" stroke-dasharray="4 2"/>'
            )
    else:
        for i, j in mst_edges:
            out.append(
                f'<line x1="{pts_x[i]:.1f}" y1="{pts_y[i]:.1f}" '
                f'x2="{pts_x[j]:.1f}" y2="{pts_y[j]:.1f}" '
                'stroke="#64748b" stroke-width="1.3" opacity="0.7"/>'
            )
        for i, j in spanner_extra:
            col = "#16a34a" if (i, j) == (0, 8) else "#0d9488"
            sw = "2.4" if (i, j) == (0, 8) else "1.3"
            out.append(
                f'<line x1="{pts_x[i]:.1f}" y1="{pts_y[i]:.1f}" '
                f'x2="{pts_x[j]:.1f}" y2="{pts_y[j]:.1f}" '
                f'stroke="{col}" stroke-width="{sw}"/>'
            )

    for idx, (px, py) in enumerate(zip(pts_x, pts_y, strict=True)):
        is_end = idx in (0, 8)
        fill = "#dc2626" if is_end else "#1e293b"
        rad = "4.4" if is_end else "3.1"
        out.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" '
            f'fill="{fill}" stroke="#ffffff" stroke-width="1.0"/>'
        )
    out.append(
        f'<text x="{pts_x[0] - 9:.1f}" y="{pts_y[0] - 7:.1f}" '
        'font-family="Inter,system-ui,sans-serif" font-size="9" '
        'font-weight="700" fill="#dc2626">A</text>'
    )
    out.append(
        f'<text x="{pts_x[8] + 4:.1f}" y="{pts_y[8] - 7:.1f}" '
        'font-family="Inter,system-ui,sans-serif" font-size="9" '
        'font-weight="700" fill="#dc2626">B</text>'
    )
    return out


svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Coastal radio relay topology comparing MST detour, complete mesh, and t-spanner" '
    'viewBox="0 0 680 190" width="680" height="190" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">'
]
svg.extend(_bay_panel(10.0, "Minimum Spanning Tree", "n−1 links · long detour A→B", "mst"))
svg.extend(_bay_panel(234.0, "Complete Radio Mesh", "O(n²) links · heavy interference", "complete"))
svg.extend(
    _bay_panel(458.0, "Geometric t-Spanner", "O(n) links · certified stretch ≤ t", "spanner")
)
svg.append("</svg>")
print("".join(svg))
```

A [geometric $t$-spanner](https://en.wikipedia.org/wiki/Geometric_spanner) formalizes that middle ground. Given a finite metric space $(S, d)$ and a chosen detour tolerance $t > 1$, a subgraph $G = (S, E)$ with edge weights $w(u, v) = d(u, v)$ is a **$t$-spanner** if every pair of stations can communicate along a graph path at most $t$ times longer than direct line-of-sight:

$$
d_G(u, v) \le t \cdot d(u, v) \qquad \forall\, u, v \in S.
$$

## Building intuition: from well-separated pairs to sparse spanners

How can we guarantee the stretch inequality for all $\binom{n}{2}$ pairs without ever inspecting all $\binom{n}{2}$ pairs individually? The key geometric idea is to group far-away points into **well-separated pairs** and certify entire blocks of pairs at once.

### Step 1: One well-separated pair replaces $\lvert A \rvert \cdot \lvert B \rvert$ pairs

Suppose two disjoint subsets $A, B \subseteq S$ fit inside enclosing balls of radius at most $\rho$, and the gap between those balls is at least $s \cdot \rho$ for some separation factor $s > 0$:

$$
d(c_A, c_B) - 2\rho \ge s\rho.
$$

Look at the geometry below: because both clusters are tiny compared to the distance separating them, *every* pair $(a', b') \in A \times B$ has nearly the same length as a single representative link $(a, b)$—within a multiplicative factor of $1 + \frac{4}{s}$.

```python exec="on" html="1" session="span-concepts"
# markdown-exec: hide
# Conceptual SVG 1: Anatomy of an s-well-separated pair (A, B).
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Geometry of an s-well-separated pair showing enclosing balls of radius rho separated by at least s rho" '
    'viewBox="0 0 660 205" width="660" height="205" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    '<rect x="10" y="10" width="640" height="185" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    # Ball A
    '<circle cx="148" cy="108" r="46" fill="#dbeafe" opacity="0.55" stroke="#2563eb" stroke-width="1.5"/>',
    '<line x1="148" y1="108" x2="112" y2="80" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="3 2"/>',
    '<text x="118" y="88" font-family="Inter,system-ui,sans-serif" font-size="10.5" font-weight="700" fill="#1d4ed8">ρ</text>',
    '<text x="148" y="48" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700" fill="#1e3a8a">Cluster A</text>',
    # Ball B
    '<circle cx="512" cy="108" r="46" fill="#dcfce7" opacity="0.55" stroke="#16a34a" stroke-width="1.5"/>',
    '<line x1="512" y1="108" x2="548" y2="80" stroke="#16a34a" stroke-width="1.2" stroke-dasharray="3 2"/>',
    '<text x="536" y="88" font-family="Inter,system-ui,sans-serif" font-size="10.5" font-weight="700" fill="#15803d">ρ</text>',
    '<text x="512" y="48" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700" fill="#14532d">Cluster B</text>',
    # Separation gap bracket between the two balls: 194 -> 466
    '<line x1="194" y1="158" x2="466" y2="158" stroke="#dc2626" stroke-width="1.8"/>',
    '<line x1="194" y1="152" x2="194" y2="164" stroke="#dc2626" stroke-width="1.6"/>',
    '<line x1="466" y1="152" x2="466" y2="164" stroke="#dc2626" stroke-width="1.6"/>',
    '<text x="330" y="176" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="10.8" font-weight="700" fill="#dc2626">gap ≥ s · ρ   (all cross-pairs differ by ≤ 4ρ)</text>',
    # Representative edge (a, b) and another pair (a', b')
    '<line x1="152" y1="106" x2="508" y2="106" stroke="#0f172a" stroke-width="2.1"/>',
    '<line x1="126" y1="128" x2="534" y2="88" stroke="#64748b" stroke-width="1.15" stroke-dasharray="4 3"/>',
    '<text x="330" y="99" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="9.8" font-weight="600" fill="#0f172a">one representative edge (a, b)</text>',
    '<text x="330" y="124" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="9.2" fill="#475569">any other pair (a′, b′) ∈ A × B</text>',
]
pts_a = [(152, 106, True), (126, 128, False), (138, 86, False), (168, 124, False), (166, 90, False)]
pts_b = [(508, 106, True), (534, 88, False), (492, 124, False), (526, 128, False), (496, 86, False)]
for x, y, rep in pts_a:
    svg.append(
        f'<circle cx="{x}" cy="{y}" r="{4.2 if rep else 3.0}" '
        f'fill="{"#dc2626" if rep else "#1e293b"}" stroke="#ffffff" stroke-width="0.9"/>'
    )
for x, y, rep in pts_b:
    svg.append(
        f'<circle cx="{x}" cy="{y}" r="{4.2 if rep else 3.0}" '
        f'fill="{"#dc2626" if rep else "#1e293b"}" stroke="#ffffff" stroke-width="0.9"/>'
    )
svg.extend(
    [
        '<text x="152" y="121" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="700" fill="#dc2626">a</text>',
        '<text x="508" y="121" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="700" fill="#dc2626">b</text>',
        '<text x="117" y="138" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#334155">a′</text>',
        '<text x="539" y="86" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#334155">b′</text>',
        "</svg>",
    ]
)
print("".join(svg))
```

In a Callahan–Kosaraju [well-separated pair decomposition (WSPD)](../algorithms/wspd.md)[^1], choosing $s = \frac{4(t + 1)}{t - 1}$ and adding **one edge per pair** (`method="wspd"`) immediately certifies worst-case stretch $\le t$ in $O(n \log n)$ time without any shortest-path checks.

### Step 2: Why raw WSPD spanners are dense—and how greedy subtree pruning solves it

There is a classic practical catch documented by Farshi & Gudmundsson[^4]: for $t = 2.0$, the raw WSPD formula demands $s = 12$, and the number of pairs grows as $O(s^d n)$. Even in 2D, raw WSPD $2$-spanners routinely emit **$50n$–$100n$ edges**—nearly twenty times denser than a 2D Delaunay triangulation ($\approx 3n$ edges)!

At the other extreme sits the **greedy $t$-spanner**: inspect pairs $(u, v)$ in ascending distance order and insert edge $(u, v)$ *only* if the current graph has no path shorter than $t \cdot d(u, v)$. The greedy spanner is famously sparse ($\approx 1.4n$ edges in 2D at $t = 2.0$—**sparser than Delaunay**!), but sorting all $\binom{n}{2}$ pairs naively uses $O(n^2)$ memory.

The linear-space framework of **Alewijnse, Bouts, ten Brink, and Buchin**[^2] and **Bouts, ten Brink, and Buchin**[^3] combines the best of both worlds—and is the **default** (`method="greedy"`) in [t_spanner][spatial_trees.wspd.t_spanner]:

1. Seed a min-heap with the $O(n)$ internal child-node pairs of the tree (linear space—never materializing $\binom{n}{2}$ pairs).
2. Pop node pairs $(u, v)$ in ascending lower-bound distance $d_{\min}(u, v)$. Because every intra-subtree distance $\le r_u, r_v < d_{\min}(u, v)$ has *already* been processed, every point $p \in u$ already has a path of length $\le t \cdot r_u$ to $\mathrm{rep}_u$, and every $q \in v$ has a path of length $\le t \cdot r_v$ to $\mathrm{rep}_v$.
3. Run a single bounded metric A\* check between the two representatives $\mathrm{rep}_u$ and $\mathrm{rep}_v$. Whenever the existing spanner $G$ already satisfies

$$
\delta_G(\mathrm{rep}_u, \mathrm{rep}_v) \le t \cdot \bigl(d_{\min}(u, v) - r_u - r_v\bigr),
$$

the triangle inequality guarantees $\delta_G(p, q) \le t \cdot r_u + \delta_G(\mathrm{rep}_u, \mathrm{rep}_v) + t \cdot r_v \le t \cdot d_{\min}(u, v) \le t \cdot d(p, q)$ for **every** pair $(p, q) \in u \times v$, so the entire subtree pair is pruned at once!

```python exec="on" html="1" session="span-concepts"
# markdown-exec: hide
# Conceptual SVG 2: Alewijnse–Bouts–ten Brink–Buchin subtree-pair pruning certificate.
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Subtree-pair pruning certificate proving every cross pair in u x v is already covered by existing spanner path" '
    'viewBox="0 0 660 220" width="660" height="220" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    '<rect x="10" y="10" width="640" height="200" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    # Subtree u
    '<circle cx="132" cy="116" r="46" fill="#fef3c7" opacity="0.6" stroke="#d97706" stroke-width="1.5"/>',
    '<text x="132" y="56" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700" fill="#92400e">Subtree u (radius rᵤ)</text>',
    # Subtree v
    '<circle cx="528" cy="116" r="46" fill="#fef3c7" opacity="0.6" stroke="#d97706" stroke-width="1.5"/>',
    '<text x="528" y="56" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="11" font-weight="700" fill="#92400e">Subtree v (radius rᵥ)</text>',
    # Existing intra-subtree paths (already processed!)
    '<polyline points="102,134 116,120 132,116" fill="none" stroke="#16a34a" stroke-width="2.1"/>',
    '<polyline points="528,116 544,126 558,104" fill="none" stroke="#16a34a" stroke-width="2.1"/>',
    # Existing spanner bridge path between rep_u and rep_v (curved green hops)
    '<polyline points="132,116 210,82 315,74 425,86 528,116" fill="none" stroke="#16a34a" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>',
    # Intermediate relay nodes on existing spanner path
    '<circle cx="210" cy="82" r="3.4" fill="#16a34a" stroke="#ffffff" stroke-width="0.9"/>',
    '<circle cx="315" cy="74" r="3.4" fill="#16a34a" stroke="#ffffff" stroke-width="0.9"/>',
    '<circle cx="425" cy="86" r="3.4" fill="#16a34a" stroke="#ffffff" stroke-width="0.9"/>',
    # Direct p <-> q chord being certified
    '<line x1="102" y1="134" x2="558" y2="104" stroke="#2563eb" stroke-width="1.3" stroke-dasharray="4 3" opacity="0.8"/>',
    # d_min(u, v) gap bar
    '<line x1="178" y1="168" x2="482" y2="168" stroke="#64748b" stroke-width="1.5"/>',
    '<line x1="178" y1="162" x2="178" y2="174" stroke="#64748b" stroke-width="1.4"/>',
    '<line x1="482" y1="162" x2="482" y2="174" stroke="#64748b" stroke-width="1.4"/>',
    '<text x="330" y="185" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="10.2" font-weight="600" fill="#334155">d_min(u, v) ≤ d(p, q)  for all p ∈ u, q ∈ v</text>',
    # Path labels
    '<text x="320" y="61" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="10.4" font-weight="700" fill="#15803d">existing path δ_G(repᵤ, repᵥ) ≤ t · (d_min − rᵤ − rᵥ)</text>',
    '<text x="330" y="138" text-anchor="middle" font-family="Inter,system-ui,sans-serif" font-size="9.5" fill="#1d4ed8">prunes ALL |u|·|v| pairs (p, q) in one A* check!</text>',
    # Key vertices
    '<circle cx="132" cy="116" r="4.6" fill="#dc2626" stroke="#ffffff" stroke-width="1.1"/>',
    '<circle cx="528" cy="116" r="4.6" fill="#dc2626" stroke="#ffffff" stroke-width="1.1"/>',
    '<circle cx="102" cy="134" r="3.6" fill="#2563eb" stroke="#ffffff" stroke-width="0.9"/>',
    '<circle cx="558" cy="104" r="3.6" fill="#2563eb" stroke="#ffffff" stroke-width="0.9"/>',
    '<text x="135" y="132" font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="700" fill="#dc2626">repᵤ</text>',
    '<text x="518" y="132" text-anchor="end" font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="700" fill="#dc2626">repᵥ</text>',
    '<text x="95" y="148" font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="700" fill="#2563eb">p</text>',
    '<text x="564" y="102" font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="700" fill="#2563eb">q</text>',
    '<text x="108" y="109" font-family="Inter,system-ui,sans-serif" font-size="8.6" font-weight="600" fill="#15803d">≤ t·rᵤ</text>',
    '<text x="540" y="140" font-family="Inter,system-ui,sans-serif" font-size="8.6" font-weight="600" fill="#15803d">≤ t·rᵥ</text>',
    "</svg>",
]
print("".join(svg))
```

## Interactive $t$-spanner explorer

Explore the sparsity-versus-stretch trade-off **live in WebAssembly** (`wasm/wspd`). Drag the continuous **target stretch $t \in [1.10, 4.00]$** slider, switch between **Greedy (default)**, **Pruned WSPD**, **Raw WSPD**, and **MST**, and **click any two stations $A$ and $B$** to compare the direct line-of-sight chord (dashed blue) against the shortest routed path in the active network (solid green/red).

<div data-app-widget="spanner"></div>

## Step-by-step code walkthrough

Constructing all three spanner families over a [SplitTree][spatial_trees.split_tree.SplitTree] takes one call to [t_spanner][spatial_trees.wspd.t_spanner] and immediately exposes the sparsity gap between greedy, pruned, and raw WSPD graphs.

```python exec="on" source="material-block" session="span"
import numpy as np
from spatial_trees import SplitTree, data, mst, t_spanner

sites = data.coastal_bay(64, seed=9)
tree = SplitTree(sites)
emst = mst(tree)
sp_greedy = t_spanner(tree, t=2.0)  # default: method="greedy"
sp_pruned = t_spanner(tree, t=2.0, method="pruned")
sp_wspd = t_spanner(tree, t=2.0, method="wspd")
print(
    f"n=64: MST={len(emst.edges)} e, greedy={len(sp_greedy.edges)} e, "
    f"pruned={len(sp_pruned.edges)} e, raw WSPD={len(sp_wspd.edges)} e"
)
```

Notice how `method="greedy"` adds just a handful of cross-bay shortcut links over the MST while still certifying worst-case stretch $\le 2.0$ across every pair of towers.

## Scaling & sparsity comparison

The benchmark below compares all three `t_spanner` methods (`greedy`, `pruned`, and raw `wspd`) at $t = 2.0$ against 2D `scipy.spatial.Delaunay` triangulation (a certified $1.998$-spanner in 2D Euclidean space[^5]) and a naive $O(n^2 \log n)$ Python pairwise greedy baseline on clustered 2D sites (`float64`, single-threaded)[^env].

```python exec="on" html="1" session="span-bench"
# markdown-exec: hide
import importlib
import docs._bench_charts as _bc

importlib.reload(_bc)
from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

rows_raw = load_results("applications")["spanners"]
ns = [r["n"] for r in rows_raw]
cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in ns]
t_rows = [
    {"group": "spatial-trees (t=2.0, arbitrary d & metrics, 1T)"},
    {
        "label": "t_spanner (greedy)",
        "lib_key": "st_greedy_spanner",
        "values": {f"n{r['n']}": r["st_greedy_ms"] for r in rows_raw},
        "subs": {f"n{r['n']}": f"{r['st_greedy_edges']:,} e" for r in rows_raw},
    },
    {
        "label": "t_spanner (pruned)",
        "lib_key": "pruned_spanner",
        "values": {f"n{r['n']}": r["pruned_ms"] for r in rows_raw},
        "subs": {f"n{r['n']}": f"{r['pruned_edges']:,} e" for r in rows_raw},
    },
    {
        "label": "t_spanner (wspd)",
        "lib_key": "wspd_spanner",
        "values": {f"n{r['n']}": r["wspd_ms"] for r in rows_raw},
        "subs": {f"n{r['n']}": f"{r['wspd_edges']:,} e" for r in rows_raw},
    },
    {"group": "Reference baselines (1T)"},
    {
        "label": "scipy.Delaunay (2D only)",
        "lib_key": "delaunay_spanner",
        "values": {f"n{r['n']}": r["delaunay_ms"] for r in rows_raw},
        "subs": {f"n{r['n']}": f"{r['delaunay_edges']:,} e" for r in rows_raw},
    },
    {
        "label": "Naive greedy (Python)",
        "lib_key": "greedy_spanner",
        "values": {f"n{r['n']}": r["greedy_ms"] for r in rows_raw},
        "subs": {
            f"n{r['n']}": f"{r['greedy_edges']:,} e"
            for r in rows_raw
            if r["greedy_edges"] is not None
        },
    },
]
print(
    render_heat_table(
        row_header="Solver",
        columns=cols,
        rows=t_rows,
        orient="cols",
        col_unit="ms · edge count",
        ref_row_idx=4,
        ref_label="Naive greedy (Python)",
        unit="ms (t=2.0, 2D clustered, 1T)",
        footnote=(
            "t_spanner(greedy) matches the exact greedy edge set edge-for-edge (verified <= 2.0x stretch); "
            "Delaunay is 2D Euclidean only (stretch < 1.998); Python greedy omitted past n=600 (>13 s)."
        ),
    )
)
print(
    render_scaling_chart(
        "2-Spanner Construction — spatial-trees vs. Delaunay & Naive Greedy (1T)",
        [f"n={v:,}" for v in ns],
        [
            ("st_greedy_spanner", [r["st_greedy_ms"] for r in rows_raw]),
            ("pruned_spanner", [r["pruned_ms"] for r in rows_raw]),
            ("wspd_spanner", [r["wspd_ms"] for r in rows_raw]),
            ("delaunay_spanner", [r["delaunay_ms"] for r in rows_raw]),
            ("greedy_spanner", [r["greedy_ms"] for r in rows_raw]),
        ],
        x_title="Number of stations n",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=210,
    )
)
```

At $n = 600$, `t_spanner(..., method="greedy")` computes the exact greedy $2$-spanner (`840` edges, identical to the brute-force greedy baseline) in **24.9 ms** versus **13.4 s** in Python (**539×** faster). At $n = 2{,}400$, it produces **3,439 edges** (`1.43n`)—**56× sparser** than raw Callahan–Kosaraju `method="wspd"` (`193,383` edges, `16.8 ms`) and **2.09× sparser** than 2D Delaunay triangulation (`7,182` edges, `5.8 ms`). Where 2D Euclidean points with a fixed stretch bound near $2$ are sufficient and raw build speed dominates, `scipy.spatial.Delaunay` remains the fastest planar option; `t_spanner` generalizes directly to arbitrary stretch $t > 1$, higher dimensions, and non-Euclidean metric spaces (`GreedyTree` and `CoverTree`).

??? info "Choosing a spanner method & reproduction"
    - Use `method="greedy"` (default) whenever edge count, total weight, or downstream routing cost matters; it runs in $O(n)$ memory and matches the exact greedy $t$-spanner across all supported trees and metrics.
    - Use `method="wspd"` when sub-millisecond build speed matters more than graph sparsity, or `method="pruned"` when pruning an already-constructed high-separation `Wspd`.
    - Reproduce the JSON data behind this table with `just bench-data apps --only spanners`.

## More diagnostics from one WSPD

Building a single [Wspd][spatial_trees.wspd.Wspd] (over `SplitTree`, `GreedyTree`, or `CoverTree`) unlocks clearance checks, certified diameter bounds, and non-Euclidean radio networks without rebuilding the tree.

=== "Minimum clearance (`closest_pair`)"

    Locate the tightest inter-tower spacing (or top-$k$ interference candidates) directly from the well-separated pairs.

    ```python exec="on" source="material-block" session="span"
    from spatial_trees import Wspd, closest_pair, k_closest_pairs

    w = Wspd(tree, s=2.5)
    cp = closest_pair(w)
    top5 = k_closest_pairs(w, 5)
    print(f"tightest clearance={cp[2]:.3f}, top-5={np.round(top5.distances, 3).tolist()}")
    ```

=== "Network span (`approx_diameter`)"

    Bracket the worst-case end-to-end network span within a certified $(1 - \varepsilon)$ interval.

    ```python exec="on" source="material-block" session="span"
    from spatial_trees import approx_diameter

    diam = approx_diameter(tree, eps=0.02)
    print(f"diameter bracket: [{diam.distance:.3f}, {diam.upper_bound:.3f}] (pair={diam.pair})")
    ```

=== "Spherical backbone (Haversine)"

    Swap [SplitTree][spatial_trees.split_tree.SplitTree] for [GreedyTree][spatial_trees.greedy_tree.GreedyTree] with `metric="haversine"` to build geodesic spanners on Earth's surface.

    ```python exec="on" source="material-block" session="span"
    from spatial_trees import GreedyTree

    rng = np.random.default_rng(9)
    geo_rad = np.radians(np.column_stack([rng.uniform(25.0, 50.0, 80), rng.uniform(-125.0, -70.0, 80)]))
    gt = GreedyTree(geo_rad, metric="haversine")
    geo_sp = t_spanner(gt, t=2.0)
    print(f"geodesic 2-spanner edges={len(geo_sp.edges)}, stretch<={geo_sp.stretch:.2f}")
    ```

## Practical caveats

- Exact greedy spanner runtime grows with tighter stretch ($t \to 1^+$) and higher intrinsic dimension because shortest-path A\* corridors widen; switch to `method="wspd"` when build latency is more critical than edge count.
- On low-intrinsic-dimension point clouds embedded in high ambient dimension (or non-$L_p$ spaces), construct `t_spanner` or `Wspd` from [GreedyTree][spatial_trees.greedy_tree.GreedyTree] or [CoverTree][spatial_trees.covertree.CoverTree] instead of `SplitTree`.
- For minimum-weight backbones where detour stretch is unconstrained, use [mst][spatial_trees.mst.mst] or [approx_mst][spatial_trees.wspd.approx_mst] directly.

[^1]: Callahan, P. B., & Kosaraju, S. R. (1995). *A decomposition of multidimensional point sets with applications to $k$-nearest-neighbors and $n$-body potential fields*. JACM, 42(1), 67–90.
[^2]: Alewijnse, S. P. A., Bouts, Q. W., ten Brink, A. P., & Buchin, K. (2015). *Computing the greedy spanner in linear space*. Algorithmica, 73(3), 589–606 (preliminary version in *ESA* 2013).
[^3]: Bouts, Q. W., ten Brink, A. P., & Buchin, K. (2014). *A framework for computing the greedy spanner*. Proceedings of ALENEX 2014, 11–19.
[^4]: Farshi, M., & Gudmundsson, J. (2009). *Experimental study of geometric $t$-spanners*. ACM Journal of Experimental Algorithmics, 14(1.3).
[^5]: Xia, G. (2013). *The stretch factor of the Delaunay triangulation is less than 1.998*. SIAM Journal on Computing, 42(4), 1620–1659.
[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, SciPy, Rust `--release`, single-threaded `float64` (`just bench-data apps --only spanners`).
