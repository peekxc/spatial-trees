"""Apples-to-apples, progressive-disclosure renderers for `docs/benchmarks/proximity.md`."""

from __future__ import annotations

from typing import Any

from docs._bench_charts import (
    LIB_META,
    load_results,
    render_heat_table,
    render_paired_bar_chart,
    render_pareto_chart,
    render_scaling_chart,
    render_tradeoff_scatter,
)


def _details_drawer(title: str, body: str) -> str:
    """Wrap secondary tables in a collapsed MkDocs info drawer."""
    return f'<details class="info"><summary>{title}</summary>{body}</details>'


# Coordinate-partitioning Euclidean peers + exact O(n^2) fused scan reference.
EUCLID_OURS: tuple[str, ...] = ("kdtree", "quadtree")
EUCLID_EXT: tuple[str, ...] = ("pykdtree", "scipy_ckdtree", "sklearn_kdtree")
EUCLID_CHART_KEYS: tuple[str, ...] = (
    "kdtree",
    "pykdtree",
    "scipy_ckdtree",
    "sklearn_kdtree",
    "pykeops",
)


def _data() -> dict[str, Any]:
    return load_results("proximity")


def _lib_label(key: str) -> str:
    return LIB_META.get(key, {}).get("label", key)


def _build_dim_table(
    rows_raw: list[dict[str, Any]],
    dims: tuple[int, ...],
    groups: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    ref_key: str | None = "scipy_ckdtree",
    ref_label: str = "scipy.cKDTree",
    footnote: str = "",
) -> str:
    """Build a compact library-per-row table across selected dimensions."""
    by_d = {r["d"]: r for r in rows_raw if r["d"] in dims}
    ordered_dims = [d for d in dims if d in by_d]
    cols = [{"key": f"d{d}", "label": f"d = {d}", "swatch": False} for d in ordered_dims]
    present = {k for r in by_d.values() for k in r["methods"]}

    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for title, keys in groups:
        active = [k for k in keys if k in present]
        if not active:
            continue
        table_rows.append({"group": title})
        for k in active:
            vals: dict[str, float | None] = {}
            tips: dict[str, str] = {}
            for d in ordered_dims:
                m = by_d[d]["methods"].get(k)
                if m is None:
                    vals[f"d{d}"] = None
                    if k == "quadtree":
                        tips[f"d{d}"] = "QuadTree is 2D-only"
                else:
                    vals[f"d{d}"] = m["query_ms"]
                    b_str = f"build {m['build_ms']:.2f} ms" if m["build_ms"] > 0 else "no index"
                    iqr = m.get("query_iqr_ms", 0.0)
                    tips[f"d{d}"] = f"query {m['query_ms']:.2f} ms (IQR {iqr:.2f}) · {b_str}"
            if k == ref_key:
                ref_idx = data_count
            data_count += 1
            table_rows.append(
                {
                    "label": _lib_label(k),
                    "lib_key": k,
                    "values": vals,
                    "tips": tips,
                }
            )

    return render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        col_unit="query ms",
        ref_row_idx=ref_idx,
        ref_label=ref_label,
        unit="ms (query)",
        footnote=footnote,
    )


def render_euclid_primary(
    section_key: str,
    title_prefix: str,
    *,
    dims: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16),
) -> str:
    """Full d=2..16 Euclidean plot (incl. PyKeOps crossover) with collapsed table."""
    rows_raw = _data()[section_key]
    sub_rows = [r for r in rows_raw if r["d"] in dims]
    n_val = sub_rows[0]["n"]
    m_val = sub_rows[0]["m"]
    tbl = _build_dim_table(
        sub_rows,
        dims,
        (
            ("spatial-trees (1T, f64)", EUCLID_OURS),
            ("Coordinate-tree baselines (1T, f64)", EUCLID_EXT),
            ("Exact O(n²) fused scan", ("pykeops",)),
        ),
        footnote=f"n={n_val:,}, m={m_val}, k=10 (1T, float64); hover cells for build time & IQR.",
    )
    present = {k for r in sub_rows for k in r["methods"]}
    series = [
        (k, [r["methods"][k]["query_ms"] if k in r["methods"] else None for r in sub_rows])
        for k in EUCLID_CHART_KEYS
        if k in present
    ]
    svg = render_scaling_chart(
        f"{title_prefix} — Euclidean Coordinate Trees vs. PyKeOps (1T, k=10)",
        [f"d={r['d']}" for r in sub_rows],
        series,
        x_title="Ambient Euclidean dimension d",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=210,
        subtitle="Solid = spatial-trees · Dashed = external trees · Dotted = PyKeOps O(n²)",
    )
    return svg + _details_drawer("Data table", tbl)


def render_torus_primary() -> str:
    """Rotated 2D torus scaling plot with collapsed table (including d=100 build)."""
    rows_raw = _data()["exact_torus"]
    dims = (20, 40, 64, 100)
    sub_rows = [r for r in rows_raw if r["d"] in dims]
    by_d = {r["d"]: r for r in sub_rows}
    n_val, m_val = sub_rows[0]["n"], sub_rows[0]["m"]
    cols = [
        {"key": f"d{d}", "label": f"d = {d}", "unit": "query ms", "swatch": False} for d in dims
    ] + [{"key": "b100", "label": "d = 100", "unit": "build ms", "swatch": False, "heat": False}]

    groups = (
        ("Metric-space trees (intrinsic scaling)", ("greedytree", "covertree", "sklearn_balltree")),
        ("Coordinate trees (ambient splits)", ("kdtree", "scipy_ckdtree", "pykdtree")),
    )
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0
    for g_title, keys in groups:
        table_rows.append({"group": g_title})
        for k in keys:
            vals: dict[str, float | None] = {
                f"d{d}": by_d[d]["methods"][k]["query_ms"] if k in by_d[d]["methods"] else None
                for d in dims
            }
            m100 = by_d[100]["methods"].get(k)
            vals["b100"] = m100["build_ms"] if m100 else None
            tips = {
                f"d{d}": (
                    f"build {by_d[d]['methods'][k]['build_ms']:.2f} ms · "
                    f"IQR {by_d[d]['methods'][k].get('query_iqr_ms', 0.0):.2f} ms"
                )
                for d in dims
                if k in by_d[d]["methods"]
            }
            if k == "scipy_ckdtree":
                ref_idx = data_count
            data_count += 1
            table_rows.append(
                {
                    "label": _lib_label(k),
                    "lib_key": k,
                    "values": vals,
                    "tips": tips,
                    "exclude_best": {"b100"},
                }
            )

    tbl = render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="ms (query & d=100 build)",
        footnote=f"2D torus rotated into ℝ^d (n={n_val:,}, m={m_val}, k=10, 1T).",
    )
    chart_keys = ("greedytree", "covertree", "kdtree", "scipy_ckdtree", "pykdtree")
    series = [
        (k, [r["methods"][k]["query_ms"] if k in r["methods"] else None for r in sub_rows])
        for k in chart_keys
    ]
    svg = render_scaling_chart(
        "Rotated 2D Torus in ℝ^d — Intrinsic vs. Ambient Scaling (1T, k=10)",
        [f"d={r['d']}" for r in sub_rows],
        series,
        x_title="Ambient dimension d (intrinsic dimension = 2)",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=205,
        subtitle="Solid = spatial-trees · Dashed = external coordinate trees",
    )
    return svg + _details_drawer("Data table", tbl)


def render_non_lp_primary() -> str:
    """Metric trees vs metric trees with BOTH build and query latency shown explicitly."""
    rows_raw = _data()["exact_non_lp"]
    cols = [
        {"key": "ct_build", "label": "Cover build", "swatch": False, "heat": False},
        {"key": "ct_query", "label": "Cover query", "lib_key": "covertree", "swatch": True},
        {"key": "gt_build", "label": "Greedy build", "swatch": False, "heat": False},
        {"key": "gt_query", "label": "Greedy query", "lib_key": "greedytree", "swatch": True},
        {
            "key": "bt_query",
            "label": "BallTree query",
            "lib_key": "sklearn_balltree",
            "swatch": True,
        },
    ]
    table_rows: list[dict[str, Any]] = []
    for r in rows_raw:
        m = r["methods"]
        bt = m.get("sklearn_balltree")
        vals: dict[str, float | None] = {
            "ct_build": m["covertree"]["build_ms"],
            "ct_query": m["covertree"]["query_ms"],
            "gt_build": m["greedytree"]["build_ms"],
            "gt_query": m["greedytree"]["query_ms"],
            "bt_query": bt["query_ms"] if bt else None,
        }
        tips = {
            "ct_query": f"IQR {m['covertree']['query_iqr_ms']:.2f} ms",
            "gt_query": f"IQR {m['greedytree']['query_iqr_ms']:.2f} ms",
            "bt_query": (
                f"build {bt['build_ms']:.2f} ms · IQR {bt['query_iqr_ms']:.2f} ms"
                if bt
                else "Unsupported in sklearn.BallTree"
            ),
        }
        table_rows.append(
            {
                "label": f"<code>{r['metric']}</code>",
                "sub": r["domain"],
                "values": vals,
                "tips": tips,
                "exclude_best": {"ct_build", "gt_build"},
            }
        )
    tbl = render_heat_table(
        row_header="Metric",
        row_unit="domain",
        columns=cols,
        rows=table_rows,
        orient="rows",
        col_unit="ms",
        unit="ms (build & query)",
        footnote="n=4,000, m=256, k=10 (1T); bold marks fastest query per metric.",
    )
    pair_rows = []
    for r in rows_raw:
        ct_q = r["methods"]["covertree"]["query_ms"]
        gt_q = r["methods"]["greedytree"]["query_ms"]
        pair_rows.append((r["metric"], ct_q, gt_q, ""))
    svg = render_paired_bar_chart(
        "Non-Lp Metric Spaces — Query Latency: CoverTree (light) vs. GreedyTree (solid)",
        pair_rows,
        pair_labels=("CoverTree", "GreedyTree"),
        width=680,
    )
    return svg + _details_drawer("Data table (build & query, incl. sklearn.BallTree)", tbl)


def render_radius_primary() -> str:
    """Fixed-radius search (d=2, 3, 6): coordinate/ball peers + count_radius."""
    rows_raw = _data()["radius"]
    by_d = {r["d"]: r for r in rows_raw}
    dims = [r["d"] for r in rows_raw]
    cols = [{"key": f"d{d}", "label": f"d = {d}", "swatch": False} for d in dims]

    ours = ("kdtree_radius", "quadtree_radius", "kdtree_count")
    ext = ("scipy_ball", "sklearn_ball_radius")
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for g_title, keys in (("spatial-trees (CSR / count)", ours), ("External baselines", ext)):
        table_rows.append({"group": g_title})
        for k in keys:
            vals = {f"d{d}": by_d[d]["methods"].get(k) for d in dims}
            tips = {
                f"d{d}": f"r={by_d[d]['radius']:.3f} · avg {by_d[d]['mean_neighbors']:.1f} nbrs"
                for d in dims
            }
            if k == "scipy_ball":
                ref_idx = data_count
            data_count += 1
            entry: dict[str, Any] = {
                "label": _lib_label(k),
                "lib_key": k,
                "values": vals,
                "tips": tips,
            }
            if k == "kdtree_count":
                entry["pill"] = "count only"
                entry["exclude_best"] = {f"d{d}" for d in dims}
            table_rows.append(entry)

    deg_note = ", ".join(f"d={r['d']} (~{r['mean_neighbors']:.0f} nbrs)" for r in rows_raw)
    tbl = render_heat_table(
        row_header="Method",
        columns=cols,
        rows=table_rows,
        orient="cols",
        col_unit="query ms",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="ms (query)",
        footnote=f"Calibrated radii: {deg_note}; spatial-trees returns sorted CSR arrays.",
    )
    r3 = by_d[dims[1]]["methods"]
    r_hi = by_d[dims[-1]]["methods"]
    bar_keys = [
        k
        for k in ("kdtree_radius", "scipy_ball", "sklearn_ball_radius", "kdtree_count")
        if k in r3 and k in r_hi
    ]
    pair_rows = [(k, r3[k], r_hi[k], "") for k in bar_keys]
    svg = render_paired_bar_chart(
        f"Fixed-Radius Search — d={dims[1]} (light) vs. d={dims[-1]} (solid), 1T",
        pair_rows,
        pair_labels=(f"d = {dims[1]}", f"d = {dims[-1]}"),
        width=680,
    )
    return svg + _details_drawer("Data table", tbl)


def render_threading_primary() -> str:
    """Multi-threaded scaling: Euclidean coordinate trees only (1T vs all cores)."""
    rows_raw = _data()["threading"]
    by_d = {r["d"]: r for r in rows_raw}
    dims = [r["d"] for r in rows_raw]
    cols = [
        {
            "key": f"d{d}",
            "label": f"d = {d}",
            "swatch": False,
            "pill": "MT",
            "pill_class": "bm-pill-mt",
        }
        for d in dims
    ]

    groups = (
        ("spatial-trees (Rayon MT)", ("kdtree",)),
        ("External coordinate trees (MT)", ("pykdtree", "scipy_ckdtree")),
    )
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for g_title, keys in groups:
        table_rows.append({"group": g_title})
        for k in keys:
            vals: dict[str, float | None] = {}
            subs: dict[str, str] = {}
            tips: dict[str, str] = {}
            for d in dims:
                v1 = by_d[d]["1T"].get(k)
                vm = by_d[d]["MT"].get(k)
                vals[f"d{d}"] = vm
                if v1 and vm and vm > 0:
                    subs[f"d{d}"] = f"{v1 / vm:.1f}×"
                    tips[f"d{d}"] = f"1T: {v1:.2f} ms → MT: {vm:.2f} ms ({v1 / vm:.1f}×)"
            if k == "scipy_ckdtree":
                ref_idx = data_count
            data_count += 1
            table_rows.append(
                {
                    "label": _lib_label(k),
                    "lib_key": k,
                    "values": vals,
                    "subs": subs,
                    "tips": tips,
                }
            )

    tbl = render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        col_unit="ms · × speedup",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree (MT)",
        unit="ms (MT) · speedup vs. 1T",
        footnote="n=25,000, m=2,048, k=16; muted tag = dimensionless speedup vs. own 1T run.",
    )
    r6 = by_d.get(6, rows_raw[-1])
    pair_rows = [
        (k, r6["1T"][k], r6["MT"][k], f"({r6['1T'][k] / r6['MT'][k]:.1f}×)")
        for k in ("kdtree", "pykdtree", "scipy_ckdtree")
        if k in r6["1T"] and k in r6["MT"]
    ]
    svg = render_paired_bar_chart(
        f"1T (light) vs. Multi-Threaded (solid) at d={r6['d']} (n=25k, m=2,048, k=16)",
        pair_rows,
        pair_labels=("1 Thread", "All Cores (MT)"),
        width=680,
    )
    metric_tbl = _threading_metric_table(rows_raw)
    return svg + _details_drawer("Data table (coordinate & metric trees)", tbl + metric_tbl)


def _threading_metric_table(rows_raw: list[dict[str, Any]]) -> str:
    """Metric-tree multi-threaded table paired inside the threading data drawer."""
    by_d = {r["d"]: r for r in rows_raw}
    dims = [r["d"] for r in rows_raw]
    cols = [
        {
            "key": f"d{d}",
            "label": f"d = {d}",
            "swatch": False,
            "pill": "MT",
            "pill_class": "bm-pill-mt",
        }
        for d in dims
    ]
    table_rows: list[dict[str, Any]] = []
    for k in ("covertree", "greedytree"):
        vals = {f"d{d}": by_d[d]["MT"].get(k) for d in dims}
        subs = {
            f"d{d}": f"{by_d[d]['1T'][k] / by_d[d]['MT'][k]:.1f}×"
            for d in dims
            if k in by_d[d]["1T"] and k in by_d[d]["MT"]
        }
        tips = {
            f"d{d}": f"1T: {by_d[d]['1T'][k]:.2f} ms → MT: {by_d[d]['MT'][k]:.2f} ms"
            for d in dims
            if k in by_d[d]["1T"] and k in by_d[d]["MT"]
        }
        table_rows.append(
            {"label": _lib_label(k), "lib_key": k, "values": vals, "subs": subs, "tips": tips}
        )
    return render_heat_table(
        row_header="Metric Tree",
        columns=cols,
        rows=table_rows,
        orient="cols",
        col_unit="ms · × speedup",
        unit="ms (MT) · speedup vs. 1T",
        footnote="Same n=25,000, m=2,048, k=16 workload; Rayon scales metric trees 9×–12×.",
    )


def render_layout_leaf_primary() -> str:
    """Compact table + curve for KdTree layout x leaf_size at d=3."""
    rows_raw = _data()["layout_leaf"]
    cols = [
        {"key": "dfs", "lib_key": "kdtree", "label": "dfs"},
        {"key": "bfs", "lib_key": "splittree", "label": "bfs"},
        {"key": "veb", "lib_key": "nn_descent", "label": "veb"},
    ]
    table_rows: list[dict[str, Any]] = []
    for r in rows_raw:
        lays = r["layouts"]
        vals = {k: lays[k]["query_ms"] for k in ("dfs", "bfs", "veb")}
        tips = {
            k: (
                f"build {lays[k]['build_ms']:.2f} ms · "
                f"{lays[k]['n_nodes']:,} nodes · h={lays[k]['height']}"
            )
            for k in ("dfs", "bfs", "veb")
        }
        table_rows.append(
            {
                "label": f"leaf_size = {r['leaf_size']}",
                "sub": f"{lays['dfs']['n_nodes']:,} nodes",
                "values": vals,
                "tips": tips,
            }
        )
    tbl = render_heat_table(
        row_header="Leaf Size",
        row_unit="max points",
        columns=cols,
        rows=table_rows,
        orient="rows",
        col_unit="query ms",
        ref_key="dfs",
        ref_label="dfs",
        unit="ms (query)",
        footnote="Static KdTree (n=64,000, m=2,000, d=3, k=10, 1T).",
    )
    svg = render_scaling_chart(
        "KdTree Query Latency Across leaf_size and Arena Layout (n=64k, d=3, 1T)",
        [f"L={r['leaf_size']}" for r in rows_raw],
        [
            ("kdtree", [r["layouts"]["dfs"]["query_ms"] for r in rows_raw]),
            ("splittree", [r["layouts"]["bfs"]["query_ms"] for r in rows_raw]),
            ("nn_descent", [r["layouts"]["veb"]["query_ms"] for r in rows_raw]),
        ],
        x_title="Maximum leaf size",
        log_y=False,
        width=680,
        plot_height=185,
        subtitle="Red = dfs · Orange = bfs · Green = vEB cache-oblivious layout",
    )
    return svg + _details_drawer("Data table", tbl)


def render_memory_primary(regime_key: str) -> str:
    """Compact memray table + Peak Memory vs. Query Latency scatter plot."""
    reg = _data()["memory"][regime_key]
    methods = reg["methods"]
    n_pts = float(reg["n"])
    coord_ours = ("kdtree_borrow", "kdtree", "quadtree")
    coord_ext = ("pykdtree", "scipy_ckdtree", "sklearn_kdtree")
    other_ours = ("covertree", "greedytree", "splittree", "nn_descent")
    other_ext = ("sklearn_balltree", "pynndescent")
    input_mb = next(iter(methods.values()))["input_mb"]

    cols = [
        {"key": "peak_mb", "label": "Peak memory", "unit": "MB", "swatch": False},
        {"key": "query_ms", "label": "Query", "unit": "ms", "swatch": False, "pill": "1T"},
    ]
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for g_title, keys in (
        ("Coordinate trees (spatial-trees)", coord_ours),
        ("Coordinate trees (external)", coord_ext),
        ("Metric, split, & ANN indices", (*other_ours, *other_ext)),
    ):
        active = [k for k in keys if k in methods]
        if not active:
            continue
        table_rows.append({"group": g_title})
        for k in active:
            m = methods[k]
            peak_bpp = m["peak_mb"] * (1024.0 * 1024.0) / n_pts
            if k == "scipy_ckdtree":
                ref_idx = data_count
            data_count += 1
            row_entry: dict[str, Any] = {
                "label": _lib_label(k),
                "lib_key": k,
                "values": {
                    "peak_mb": m["peak_mb"],
                    "query_ms": m["query_ms"],
                },
                "tips": {
                    "peak_mb": (
                        f"{peak_bpp:.0f} B/pt peak · build {m['build_ms']:.2f} ms "
                        f"(excludes {input_mb:.2f} MB input)"
                    ),
                    "query_ms": f"build {m['build_ms']:.2f} ms · query {m['query_ms']:.2f} ms",
                },
            }
            if k == "kdtree_borrow":
                row_entry["pill"] = "copy_data=False"
            table_rows.append(row_entry)

    tbl = render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="MB / ms",
        footnote=f"Peak build heap excluding pre-allocated {input_mb:.2f} MB input array (1T).",
    )
    scatter_keys = (*coord_ours, *coord_ext, *other_ours, *other_ext)
    scatter_pts = [
        (k, methods[k]["peak_mb"], methods[k]["query_ms"]) for k in scatter_keys if k in methods
    ]
    svg = render_tradeoff_scatter(
        f"{reg['label']} — Peak Memory vs. Query Latency (1T)",
        scatter_pts,
        x_label="Peak build memory (MB, log scale; excludes input)",
        width=680,
        plot_height=205,
    )
    return svg + _details_drawer("Data table", tbl)


def render_approx_tab(dim: int) -> str:
    """Recall@10 vs Latency Pareto plot + operating-point table for NNDescent vs pynndescent."""
    entry = next(r for r in _data()["approx_highd"] if r["d"] == dim)
    exact = entry["exact_ref"]
    series = entry["series"]

    curves: list[tuple[str, list[tuple[float, float, str]]]] = []
    for key in ("nn_descent", "pynndescent", "kdtree_eps"):
        if key not in series:
            continue
        pts = [(p["query_ms"], p["recall"], p["param"]) for p in series[key]["points"]]
        curves.append((key, pts))

    pareto_svg = render_pareto_chart(
        f"High-D Approximate k-NN — d={dim} (n=10k, m=512, k=10, 1T)",
        curves,
        exact_ref_x=("Exact KdTree", exact["kdtree_query_ms"]),
        y_range=(
            max(0.50, min((p[1] for _, pts in curves for p in pts), default=0.7) - 0.04),
            1.01,
        ),
        width=680,
        plot_height=205,
    )

    cols = [
        {"key": "query_ms", "label": "Query", "unit": "ms", "swatch": False, "lower_better": True},
        {
            "key": "recall_pct",
            "label": "Recall@10",
            "unit": "%",
            "swatch": False,
            "lower_better": False,
            "precision": 1,
            "suffix": "%",
            "show_rel": False,
        },
        {
            "key": "build_ms",
            "label": "Build",
            "unit": "ms",
            "swatch": False,
            "lower_better": True,
            "show_rel": False,
            "heat": False,
        },
    ]
    table_rows: list[dict[str, Any]] = [
        {"group": "Exact reference"},
        {
            "label": "KdTree (exact)",
            "lib_key": "kdtree",
            "values": {
                "query_ms": exact["kdtree_query_ms"],
                "recall_pct": 100.0,
                "build_ms": exact["kdtree_build_ms"],
            },
            "exclude_best": {"query_ms", "recall_pct", "build_ms"},
        },
        {"group": "Approximate operating points"},
    ]
    for key in ("nn_descent", "pynndescent", "kdtree_eps"):
        if key not in series:
            continue
        pts = series[key]["points"]
        b_ms = series[key]["build_ms"]
        picks = [pts[1], pts[-2]] if len(pts) >= 4 else [pts[0], pts[-1]]
        seen: set[str] = set()
        for pt in picks:
            if pt["param"] in seen:
                continue
            seen.add(pt["param"])
            sp = exact["kdtree_query_ms"] / max(pt["query_ms"], 1e-6)
            table_rows.append(
                {
                    "label": f"{_lib_label(key)} ({pt['param']})",
                    "lib_key": key,
                    "values": {
                        "query_ms": pt["query_ms"],
                        "recall_pct": pt["recall"] * 100.0,
                        "build_ms": b_ms,
                    },
                    "tips": {"query_ms": f"{sp:.1f}× vs. exact KdTree"},
                }
            )

    tbl = render_heat_table(
        row_header="Method",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=0,
        ref_label="Exact KdTree",
        unit="ms / %",
        footnote=(
            f"d={dim} clusters (24 centers, σ=1.2, 1T); pynndescent timed after Numba JIT warm-up."
        ),
    )
    return pareto_svg + _details_drawer("Data table", tbl)


def render_rust_crates_primary() -> str:
    """Pure-Rust crate scaling plot with build & query table + d=8 bar in a drawer."""
    rows_raw = _data()["rust_crates"]
    by_d = {r["d"]: r for r in rows_raw}
    dims = [r["d"] for r in rows_raw]
    crates = ("spatial_trees", "kiddo", "rstar")
    series = [(k, [by_d[d][k]["query_ms"] for d in dims]) for k in crates]
    scale_svg = render_scaling_chart(
        "Pure-Rust Crates — Exact k-NN Query Latency (n=10k uniform, k=10, 1T)",
        [f"d={d}" for d in dims],
        series,
        x_title="Euclidean dimension d",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=195,
        subtitle="Solid = spatial_trees (dyn d) · Dashed = kiddo (const D) & rstar",
    )
    cols = [
        {"key": "b2", "label": "d=2 build", "swatch": False, "heat": False},
        {"key": "q2", "label": "d=2 query", "swatch": False},
        {"key": "q3", "label": "d=3 query", "swatch": False},
        {"key": "b8", "label": "d=8 build", "swatch": False, "heat": False},
        {"key": "q8", "label": "d=8 query", "swatch": False},
    ]
    table_rows: list[dict[str, Any]] = []
    for k in crates:
        pill = {"spatial_trees": "dyn d", "kiddo": "const D", "rstar": "R*-tree"}[k]
        table_rows.append(
            {
                "label": _lib_label(k),
                "lib_key": k,
                "pill": pill,
                "values": {
                    "b2": by_d[2][k]["build_ms"],
                    "q2": by_d[2][k]["query_ms"],
                    "q3": by_d[3][k]["query_ms"],
                    "b8": by_d[8][k]["build_ms"],
                    "q8": by_d[8][k]["query_ms"],
                },
                "tips": {"q3": f"build {by_d[3][k]['build_ms']:.2f} ms"},
            }
        )
    tbl = render_heat_table(
        row_header="Crate",
        columns=cols,
        rows=table_rows,
        orient="cols",
        col_unit="ms",
        ref_row_idx=1,
        ref_label="kiddo 5.3",
        unit="ms (build & query)",
        footnote="n=10,000 uniform, m=512, k=10, Rust --release (1T, f64).",
    )
    return scale_svg + _details_drawer("Data table", tbl)
