"""Plots-first, JSON-backed benchmark views for `mst.md`, `kernel_sums.md`, and `ordered.md`."""

from __future__ import annotations

from docs._bench_charts import (
    load_results,
    render_heat_table,
    render_paired_bar_chart,
    render_scaling_chart,
    render_th,
)


def _details_drawer(title: str, body: str) -> str:
    """Wrap numeric tables in a collapsed MkDocs info drawer."""
    return f'<details class="info"><summary>{title}</summary>{body}</details>'


# ---------------------------------------------------------------------------
# MST suite (`benchmarks/results/mst.json`)
# ---------------------------------------------------------------------------


def render_mst_scaling_2d() -> str:
    """2D clustered scaling chart with Dual-Tree Borůvka vs. Prim table in a drawer."""
    rows = load_results("mst")["scaling_2d"]
    cols = [
        {"key": "dtb_ms", "label": "KdTree Borůvka", "lib_key": "kdtree", "unit": "ms"},
        {
            "key": "pairs_pct",
            "label": "Pairs evaluated",
            "unit": "% of n²",
            "swatch": False,
            "heat": False,
            "suffix": "%",
        },
        {"key": "mreach_ms", "label": "MutualReach (k=5)", "lib_key": "mreach_kd", "unit": "ms"},
        {"key": "prim_ms", "label": "prim_mst (O(n²))", "lib_key": "prim_mst", "unit": "ms"},
    ]
    table_rows = [
        {
            "label": f"n = {r['n']:,}",
            "sub": f"{r['rounds']} rounds",
            "values": {
                "dtb_ms": r["dtb_ms"],
                "pairs_pct": r["pairs_pct"],
                "mreach_ms": r["mreach_ms"],
                "prim_ms": r["prim_ms"],
            },
            "exclude_best": {"pairs_pct", "mreach_ms"},
        }
        for r in rows
    ]
    tbl = render_heat_table(
        row_header="Size",
        row_unit="points (n)",
        columns=cols,
        rows=table_rows,
        orient="rows",
        unit="ms · % of n² (1T, f64)",
        footnote="12-cluster Gaussian mixture in ℝ²; exact MST weights verified against prim_mst.",
    )
    svg = render_scaling_chart(
        "Exact 2D MST Scaling — Dual-Tree Borůvka vs. On-Demand Prim (1T)",
        [f"n={r['n']:,}" for r in rows],
        [
            ("kdtree", [r["dtb_ms"] for r in rows]),
            ("mreach_kd", [r["mreach_ms"] for r in rows]),
            ("prim_mst", [r["prim_ms"] for r in rows]),
        ],
        x_title="Number of points n",
        log_y=True,
        width=680,
        plot_height=200,
        subtitle="Solid = Dual-Tree Borůvka · Dotted = matrix-free Prim O(n²)",
    )
    return svg + _details_drawer("Data table", tbl)


def render_mst_mreach_vs_fh() -> str:
    """Head-to-head Mutual-Reachability MST chart & table: spatial-trees (f64) vs fast-hdbscan."""
    rows = load_results("mst")["mreach_vs_fh"]
    cols = [
        {"key": "st_1t", "label": "spatial-trees 1T", "lib_key": "kdtree", "pill": "f64"},
        {"key": "fh_1t", "label": "fast-hdbscan 1T", "lib_key": "fast_hdbscan", "pill": "f32"},
        {
            "key": "st_mt",
            "label": "spatial-trees MT",
            "lib_key": "kdtree",
            "pill": "f64",
            "pill_class": "bm-pill-mt",
        },
        {
            "key": "fh_mt",
            "label": "fast-hdbscan MT",
            "lib_key": "fast_hdbscan",
            "pill": "f32",
            "pill_class": "bm-pill-mt",
        },
    ]
    table_rows = []
    for r in rows:
        rel = r.get("rel_diff")
        tip_rel = f"weight rel_diff {rel:.1e}" if rel is not None else ""
        table_rows.append(
            {
                "label": f"d = {r['d']}, n = {r['n']:,}",
                "values": {
                    "st_1t": r["st_1t_ms"],
                    "fh_1t": r.get("fh_1t_ms"),
                    "st_mt": r["st_mt_ms"],
                    "fh_mt": r.get("fh_mt_ms"),
                },
                "tips": {"st_1t": tip_rel, "st_mt": tip_rel},
            }
        )
    tbl = render_heat_table(
        row_header="Problem",
        row_unit="dim d, points n",
        columns=cols,
        rows=table_rows,
        orient="rows",
        col_unit="ms",
        unit="ms (exact MR-MST)",
        footnote="Equivalent k=6 / min_samples=5 core distances; weights match within 1.4e-8.",
    )
    r8_2 = next(r for r in rows if r["d"] == 2 and r["n"] == 8000)
    r8_8 = next(r for r in rows if r["d"] == 8 and r["n"] == 8000)
    pair_rows = [
        ("d=2 (1T)", r8_2["st_1t_ms"], r8_2["fh_1t_ms"], ""),
        ("d=2 (MT)", r8_2["st_mt_ms"], r8_2["fh_mt_ms"], ""),
        ("d=8 (1T)", r8_8["st_1t_ms"], r8_8["fh_1t_ms"], ""),
        ("d=8 (MT)", r8_8["st_mt_ms"], r8_8["fh_mt_ms"], ""),
    ]
    svg = render_paired_bar_chart(
        "Mutual-Reachability MST at n=8,000 — spatial-trees f64 (light) vs. fast-hdbscan f32",
        pair_rows,
        pair_labels=("spatial-trees (f64)", "fast-hdbscan (f32)"),
        width=680,
    )
    return svg + _details_drawer("Data table", tbl)


def render_mst_metrics() -> str:
    """General metric spanning trees (n=2,000, 1T): paired chart & full table in a drawer."""
    rows = load_results("mst")["metrics"]
    cols = [
        {"key": "kd", "label": "KdTree", "lib_key": "kdtree"},
        {"key": "gt", "label": "GreedyTree", "lib_key": "greedytree"},
        {"key": "ct", "label": "CoverTree", "lib_key": "covertree"},
        {"key": "pr", "label": "prim_mst (O(n²))", "lib_key": "prim_mst"},
    ]
    table_rows = [
        {
            "label": f"<code>{r['metric']}</code>",
            "sub": r["domain"],
            "values": {
                "kd": r.get("kdtree_ms"),
                "gt": r["greedytree_ms"],
                "ct": r["covertree_ms"],
                "pr": r["prim_ms"],
            },
            "tips": {"kd": "KdTree supports Lp metrics only"} if "kdtree_ms" not in r else {},
        }
        for r in rows
    ]
    tbl = render_heat_table(
        row_header="Metric",
        row_unit="domain",
        columns=cols,
        rows=table_rows,
        orient="rows",
        col_unit="ms",
        unit="ms (1T, n=2,000)",
        footnote="Includes tree build + Dual-Tree Borůvka; total MST weights match prim_mst.",
    )
    pair_rows = []
    for r in rows:
        best_tree = min(v for v in (r.get("kdtree_ms"), r["greedytree_ms"]) if v is not None)
        lbl = f"{r['metric']} ({r['domain']})"
        pair_rows.append((lbl, best_tree, r["prim_ms"], ""))
    svg = render_paired_bar_chart(
        "General-Metric MST (n=2,000, 1T) — Best Tree Solver (light) vs. prim_mst O(n²) (solid)",
        pair_rows,
        pair_labels=("Best tree (Kd/Greedy)", "prim_mst (O(n²))"),
        width=680,
    )
    return svg + _details_drawer("Data table", tbl)


def render_mst_dim_crossover() -> str:
    """Ambient dimension sweep (d=2..16) chart with table in a drawer."""
    rows = load_results("mst")["dim_sweep"]
    cols = [
        {"key": "kd", "label": "KdTree Borůvka", "lib_key": "kdtree", "unit": "ms"},
        {
            "key": "kd_pct",
            "label": "KdTree pairs",
            "unit": "% of n²",
            "swatch": False,
            "heat": False,
            "suffix": "%",
        },
        {"key": "ct", "label": "CoverTree Borůvka", "lib_key": "covertree", "unit": "ms"},
        {"key": "pr", "label": "prim_mst (O(n²))", "lib_key": "prim_mst", "unit": "ms"},
    ]
    table_rows = [
        {
            "label": f"d = {r['d']}",
            "values": {
                "kd": r["kdtree_ms"],
                "kd_pct": r["kdtree_pairs_pct"],
                "ct": r["covertree_ms"],
                "pr": r["prim_ms"],
            },
            "exclude_best": {"kd_pct"},
        }
        for r in rows
    ]
    tbl = render_heat_table(
        row_header="Dim",
        row_unit="ambient d",
        columns=cols,
        rows=table_rows,
        orient="rows",
        unit="ms · % of n² (n=2,500, 1T)",
        footnote="Clustered Gaussian mixture; box pruning weakens as ambient dimension grows.",
    )
    svg = render_scaling_chart(
        "Exact MST Runtime vs. Ambient Dimension (n=2,500, clustered, 1T)",
        [f"d={r['d']}" for r in rows],
        [
            ("kdtree", [r["kdtree_ms"] for r in rows]),
            ("covertree", [r["covertree_ms"] for r in rows]),
            ("prim_mst", [r["prim_ms"] for r in rows]),
        ],
        x_title="Ambient Euclidean dimension d",
        log_y=True,
        width=680,
        plot_height=195,
        subtitle="Solid = Dual-Tree Borůvka · Dotted = matrix-free Prim O(n²)",
    )
    return svg + _details_drawer("Data table", tbl)


def render_mst_torus() -> str:
    """Embedded 2D torus MST scaling chart across d=20..64 with table in a drawer."""
    rows = load_results("mst")["torus_mst"]
    table_rows = [
        {
            "label": f"d = {r['d']}",
            "values": {"kd": r["kdtree_ms"], "ct": r["covertree_ms"], "pr": r["prim_ms"]},
        }
        for r in rows
    ]
    tbl = render_heat_table(
        row_header="Ambient d",
        row_unit="dimension",
        columns=[
            {"key": "kd", "label": "KdTree Borůvka", "lib_key": "kdtree"},
            {"key": "ct", "label": "CoverTree Borůvka", "lib_key": "covertree"},
            {"key": "pr", "label": "prim_mst (O(n²))", "lib_key": "prim_mst"},
        ],
        rows=table_rows,
        orient="rows",
        col_unit="ms",
        unit="ms (n=2,500, 1T)",
        footnote="2D torus embedded isometrically in ℝ^d (intrinsic dim = 2).",
    )
    svg = render_scaling_chart(
        "2D Torus MST Embedded in ℝ^d — Intrinsic Pruning vs. Prim (n=2,500, 1T)",
        [f"d={r['d']}" for r in rows],
        [
            ("kdtree", [r["kdtree_ms"] for r in rows]),
            ("covertree", [r["covertree_ms"] for r in rows]),
            ("prim_mst", [r["prim_ms"] for r in rows]),
        ],
        x_title="Ambient dimension d (intrinsic dimension = 2)",
        log_y=False,
        width=680,
        plot_height=195,
        subtitle="Solid = Dual-Tree Borůvka · Dotted = matrix-free Prim O(n²)",
    )
    return svg + _details_drawer("Data table", tbl)


# ---------------------------------------------------------------------------
# Kernel Sums suite (`benchmarks/results/kernel_sums.json`)
# ---------------------------------------------------------------------------


def render_kernel_scaling_direct() -> str:
    """Order-0 and Order-2 Barnes-Hut vs direct O(n²) scaling chart with table in a drawer."""
    rows = load_results("kernel_sums")["scaling_direct"]
    cols = [
        {"key": "direct", "label": "Direct O(n²)", "lib_key": "direct_o2", "unit": "ms"},
        {
            "key": "o0",
            "label": "BH order 0",
            "lib_key": "bh_order0",
            "unit": "ms · rel L₂",
        },
        {
            "key": "o2",
            "label": "BH order 2",
            "lib_key": "bh_order2",
            "unit": "ms · rel L₂",
        },
    ]
    table_rows = []
    for r in rows:
        subs = {}
        if r["order0_err"] is not None:
            subs["o0"] = f"err {r['order0_err']:.1e}"
        if r["order2_err"] is not None:
            subs["o2"] = f"err {r['order2_err']:.1e}"
        table_rows.append(
            {
                "label": f"n = {r['n']:,}",
                "values": {"direct": r["direct_ms"], "o0": r["order0_ms"], "o2": r["order2_ms"]},
                "subs": subs,
            }
        )
    tbl = render_heat_table(
        row_header="Size",
        row_unit="points (n)",
        columns=cols,
        rows=table_rows,
        orient="rows",
        unit="ms · rel L₂ error (1T, θ=0.5)",
        footnote=(
            "12-cluster planar cloud, InverseSquare(eps=1e-2); "
            "muted tag = dimensionless relative L₂ error vs. exact."
        ),
    )
    svg = render_scaling_chart(
        "Planar Kernel Sums — Approximate O(n log n) vs. Exact O(n²) (θ=0.5)",
        [f"n={r['n']:,}" for r in rows],
        [
            ("bh_order0", [r["order0_ms"] for r in rows]),
            ("bh_order2", [r["order2_ms"] for r in rows]),
            ("direct_o2", [r["direct_ms"] for r in rows]),
        ],
        x_title="Number of planar points n",
        log_y=True,
        width=680,
        plot_height=200,
        subtitle="Solid = Barnes-Hut (order 2 ≈ 10⁻⁴ rel L₂ error) · Dotted = Direct exact O(n²)",
    )
    return svg + _details_drawer("Data table", tbl)


def render_kernel_accuracy_tradeoff() -> str:
    """Relative L2 error across opening angles theta (0.8, 0.5, 0.3) with table in a drawer."""
    rows = load_results("kernel_sums")["accuracy_tradeoff"]
    thetas = [0.8, 0.5, 0.3]
    by_key = {(r["order"], r["theta"]): r for r in rows}
    svg = render_scaling_chart(
        "Relative L₂ Error vs. Opening Angle θ (n=3,000, InverseSquare, 1T)",
        [f"θ={t:.1f}" for t in thetas],
        [
            ("bh_order0", [by_key[(0, t)]["rel_l2"] for t in thetas]),
            ("bh_order2", [by_key[(2, t)]["rel_l2"] for t in thetas]),
        ],
        x_title="Opening angle θ (smaller = tighter acceptance)",
        y_unit="rel L2 error",
        log_y=True,
        width=680,
        plot_height=195,
        subtitle="Lower is more accurate · Expand Data table for exact runtimes",
    )
    lines = [
        '<div class="bm-table-wrap"><table class="bm-table"><thead><tr>',
        render_th("Configuration", "order, θ"),
        render_th("Runtime", "ms"),
        render_th("Relative L₂ error"),
        "</tr></thead><tbody>",
    ]
    for r in rows:
        o_cls = "bm-row-head bm-row-ours" if r["order"] == 2 else "bm-row-head"
        lines.append(
            f'<tr><td class="{o_cls}">order = {r["order"]}, θ = {r["theta"]:.1f}</td>'
            f'<td><span class="bm-val">{r["ms"]:.2f}</span></td>'
            f"<td><code>{r['rel_l2']:.2e}</code></td></tr>"
        )
    lines.append(
        "</tbody></table>"
        '<div class="bm-table-foot"><span>'
        "n=3,000 clustered planar points, InverseSquare(1e-2), 1T."
        "</span></div></div>"
    )
    return svg + _details_drawer("Data table", "".join(lines))


def render_kernel_pykeops_crossover() -> str:
    """Barnes-Hut vs. PyKeOps CPU crossover chart with 4-kernel table in a drawer."""
    d = load_results("kernel_sums")
    ker_rows = d["pykeops_kernels"]
    sc_rows = d["pykeops_scaling"]
    if not ker_rows:
        return "<p><em>PyKeOps comparison not recorded in this snapshot.</em></p>"

    cols = [
        {
            "key": "bh0",
            "label": "BH order 0",
            "lib_key": "bh_order0",
            "unit": "ms · rel L₂",
        },
        {
            "key": "bh2",
            "label": "BH order 2",
            "lib_key": "bh_order2",
            "unit": "ms · rel L₂",
        },
        {"key": "keops", "label": "PyKeOps CPU (exact)", "lib_key": "pykeops", "unit": "ms"},
    ]
    table_rows = [
        {
            "label": f"<code>{r['kernel']}</code>",
            "values": {"bh0": r["bh0_ms"], "bh2": r["bh2_ms"], "keops": r["keops_ms"]},
            "subs": {
                "bh0": f"err {r['bh0_err']:.1e}",
                "bh2": f"err {r['bh2_err']:.1e}",
                "keops": "exact",
            },
            "exclude_best": {"keops"},
        }
        for r in ker_rows
    ]
    tbl = render_heat_table(
        row_header="Kernel",
        row_unit="σ = 1.5",
        columns=cols,
        rows=table_rows,
        orient="rows",
        unit="ms · rel L₂ error (5k → 5k, 1T)",
        footnote=(
            "Weighted 2D sums (θ=0.5); PyKeOps is exact O(n²) timed after C++ JIT compilation."
        ),
    )
    svg = render_scaling_chart(
        "Approximate O(n log n) Barnes-Hut vs. Exact O(n²) PyKeOps CPU (weighted, 1T)",
        [f"n={r['n']:,}" for r in sc_rows],
        [
            ("gauss_bh2", [r["gauss_bh2_ms"] for r in sc_rows]),
            ("invsq_bh2", [r["invsq_bh2_ms"] for r in sc_rows]),
            ("pykeops", [r["gauss_keops_ms"] for r in sc_rows]),
        ],
        x_title="Number of planar points n",
        log_y=True,
        width=680,
        plot_height=200,
        subtitle="Solid = BH order-2 (~3e-4 to 7e-4 rel L₂ err) · Dotted = PyKeOps exact Gaussian",
    )
    return svg + _details_drawer("Data table (5k kernel breakdown)", tbl)


# ---------------------------------------------------------------------------
# Ordered & Interval Trees suite (`benchmarks/results/ordered.json`)
# ---------------------------------------------------------------------------


def render_ordered_1d_numpy() -> str:
    """1D trees vs. NumPy scans & stdlib bisect scaling chart with table in a drawer."""
    one_d = load_results("ordered")["one_d"]
    svg = render_scaling_chart(
        "1D Ordered & Interval Queries vs. NumPy & bisect (q=1,000, 1T)",
        [f"n={r['n']:,}" for r in one_d],
        [
            ("segtree", [r["segtree_ms"] for r in one_d]),
            ("ivtree", [r["ivtree_ms"] for r in one_d]),
            ("btree_count", [r["btree_count_ms"] for r in one_d]),
            ("bisect_count", [r["bisect_count_ms"] for r in one_d]),
            ("numpy_sum", [r["numpy_sum_ms"] for r in one_d]),
            ("numpy_stab", [r["numpy_stab_ms"] for r in one_d]),
        ],
        x_title="Number of elements / intervals n",
        log_y=True,
        width=680,
        plot_height=205,
        subtitle="Solid = spatial-trees · Dashed = stdlib bisect · Dotted = NumPy O(n) scans",
    )
    lines = [
        '<div class="bm-table-wrap"><table class="bm-table"><thead><tr>',
        render_th("Size n", "count"),
        render_th("SegmentTree / NumPy", "ms"),
        render_th("IntervalTree / NumPy", "ms"),
        render_th("BTree scan / count / bisect", "ms"),
        "</tr></thead><tbody>",
    ]
    for r in one_d:
        lines.append(
            f'<tr><td class="bm-row-head">{r["n"]:,}</td>'
            f'<td class="bm-best"><span class="bm-val">{r["segtree_ms"]:.2f}</span>'
            f'<span class="bm-sub">vs {r["numpy_sum_ms"]:.2f}</span></td>'
            f'<td class="bm-best"><span class="bm-val">{r["ivtree_ms"]:.2f}</span>'
            f'<span class="bm-sub">vs {r["numpy_stab_ms"]:.2f}</span></td>'
            f'<td><span class="bm-val">{r["btree_scan_ms"]:.2f}</span>'
            f'<span class="bm-sub">cnt {r["btree_count_ms"]:.2f} · '
            f"bisect {r['bisect_count_ms']:.2f}</span></td></tr>"
        )
    lines.append(
        "</tbody></table>"
        '<div class="bm-table-foot"><span>'
        "q=1,000 random queries (1T); bisect operates on a static sorted array."
        "</span></div></div>"
    )
    return svg + _details_drawer("Data table", "".join(lines))


def render_ordered_1d_pypi() -> str:
    """1D compiled Rust trees vs. pure-Python PyPI packages chart with table in a drawer."""
    eco = load_results("ordered")["py_ecosystem"]
    if not eco:
        return "<p><em>PyPI ecosystem comparison not recorded in this snapshot.</em></p>"

    svg = render_scaling_chart(
        "Compiled Rust vs. Pure-Python PyPI Packages (q=1,000 queries, 1T)",
        [f"n={r['n']:,}" for r in eco],
        [
            ("ivtree", [r["iv_stab_st_ms"] for r in eco]),
            ("pypi_ivtree", [r["iv_stab_py_ms"] for r in eco]),
            ("btree_scan", [r["bt_scan_st_ms"] for r in eco]),
            ("sortedlist", [r["bt_scan_sl_ms"] for r in eco]),
        ],
        x_title="Number of intervals / keys n",
        log_y=True,
        width=680,
        plot_height=200,
        subtitle="Solid = spatial-trees (Rust) · Dashed = pure-Python PyPI packages",
    )
    e_lines = [
        '<div class="bm-table-wrap"><table class="bm-table"><thead><tr>',
        render_th("Size n", "count"),
        render_th("IntervalTree build / PyPI", "ms"),
        render_th("IntervalTree stab / PyPI", "ms"),
        render_th("BTree scan / SortedList", "ms"),
        "</tr></thead><tbody>",
    ]
    for r in eco:
        e_lines.append(
            f'<tr><td class="bm-row-head">{r["n"]:,}</td>'
            f'<td class="bm-best"><span class="bm-val">{r["iv_build_st_ms"]:.2f}</span>'
            f'<span class="bm-sub">vs {r["iv_build_py_ms"]:.1f}</span></td>'
            f'<td class="bm-best"><span class="bm-val">{r["iv_stab_st_ms"]:.2f}</span>'
            f'<span class="bm-sub">vs {r["iv_stab_py_ms"]:.1f}</span></td>'
            f'<td class="bm-best"><span class="bm-val">{r["bt_scan_st_ms"]:.2f}</span>'
            f'<span class="bm-sub">vs {r["bt_scan_sl_ms"]:.2f}</span></td></tr>'
        )
    e_lines.append(
        "</tbody></table>"
        '<div class="bm-table-foot"><span>'
        "Compiled Rust extension vs. pure-Python PyPI packages (q=1,000, 1T)."
        "</span></div></div>"
    )
    return svg + _details_drawer("Data table", "".join(e_lines))


def render_ordered_box_2d() -> str:
    """Dynamic SpatialBTree vs static QuadTree, KdTree, and NumPy masking scaling chart."""
    rows = load_results("ordered")["box_2d"]
    svg = render_scaling_chart(
        "2D Box Queries — Dynamic SpatialBTree vs. Static Trees & NumPy (200 boxes, 1T)",
        [f"n={r['n']:,}" for r in rows],
        [
            ("spatial_btree", [r["spatial_btree_ms"] for r in rows]),
            ("quadtree", [r["quadtree_ms"] for r in rows]),
            ("kdtree", [r["kdtree_ms"] for r in rows]),
            ("numpy_mask", [r["numpy_mask_ms"] for r in rows]),
        ],
        x_title="Number of planar points n",
        log_y=True,
        width=680,
        plot_height=200,
        subtitle="Solid = spatial-trees (SpatialBTree is dynamic) · Dotted = NumPy 2D mask",
    )
    cols = [
        {"key": "sb", "label": "SpatialBTree", "lib_key": "spatial_btree", "pill": "dynamic"},
        {"key": "qt", "label": "QuadTree", "lib_key": "quadtree", "pill": "static"},
        {"key": "kd", "label": "KdTree", "lib_key": "kdtree", "pill": "static"},
        {"key": "np", "label": "NumPy mask", "lib_key": "numpy_mask"},
    ]
    table_rows = [
        {
            "label": f"n = {r['n']:,}",
            "values": {
                "sb": r["spatial_btree_ms"],
                "qt": r["quadtree_ms"],
                "kd": r["kdtree_ms"],
                "np": r["numpy_mask_ms"],
            },
        }
        for r in rows
    ]
    tbl = render_heat_table(
        row_header="Size",
        row_unit="points (n)",
        columns=cols,
        rows=table_rows,
        orient="rows",
        col_unit="ms",
        unit="ms (200 boxes, 1T)",
        footnote="Uniform points in [0, 100]²; exact hit sets verified across all four methods.",
    )
    return svg + _details_drawer("Data table", tbl)


def render_ordered_rust_crates() -> str:
    """Pure-Rust crate 2D box query paired bar chart with table in a drawer."""
    rows = load_results("ordered")["rust_box"]
    pair_rows = [(r["key"], r["build_ms"], r["query_ms"], "") for r in rows]
    svg = render_paired_bar_chart(
        "Pure-Rust 2D Box Queries (n=20k, 500 boxes, 1T) — Build (light) vs. Query (solid)",
        pair_rows,
        pair_labels=("Build (ms)", "500 box queries (ms)"),
        width=680,
    )
    cols = [
        {"key": "build_ms", "label": "Build", "unit": "ms", "swatch": False},
        {"key": "query_ms", "label": "500 box queries", "unit": "ms", "swatch": False},
    ]
    table_rows = [
        {
            "label": r["label"],
            "lib_key": r["key"],
            "sub": r["domain"],
            "values": {"build_ms": r["build_ms"], "query_ms": r["query_ms"]},
        }
        for r in rows
    ]
    tbl = render_heat_table(
        row_header="Crate",
        row_unit="coordinate domain",
        columns=cols,
        rows=table_rows,
        orient="cols",
        unit="ms (n=20,000, 1T)",
        footnote="Pure-Rust uniform 2D points, 500 rectangular box queries, f64.",
    )
    return svg + _details_drawer("Data table", tbl)
