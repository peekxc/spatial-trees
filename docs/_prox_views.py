"""Compact, tall-table and progressive-disclosure renderers for `proximity.md`."""

from __future__ import annotations

from typing import Any

from docs._bench_charts import (
    LIB_META,
    load_results,
    render_heat_table,
    render_kpi_strip,
    render_paired_bar_chart,
    render_pareto_chart,
    render_scaling_chart,
    render_stacked_bar_chart,
    render_takeaway,
    render_tradeoff_scatter,
)


def _data() -> dict[str, Any]:
    return load_results("proximity")


def _lib_label(key: str) -> str:
    return LIB_META.get(key, {}).get("label", key)


def render_overview_kpis() -> str:
    """Render 4 headline KPI cards emphasizing 2D/3D/<=6D and low-intrinsic regimes."""
    d = _data()
    rad2 = next(r for r in d["radius"] if r["d"] == 2)["methods"]
    qt_r2 = rad2["quadtree_radius"]
    sp_r2 = rad2["scipy_ball"]

    t100 = next(r for r in d["exact_torus"] if r["d"] == 100)["methods"]
    gt100 = t100["greedytree"]["query_ms"]
    sp100 = t100["scipy_ckdtree"]["query_ms"]

    th3 = next(r for r in d["threading"] if r["d"] == 3)
    kd3_1t = th3["1T"]["kdtree"]
    kd3_mt = th3["MT"]["kdtree"]
    sp3_mt = th3["MT"]["scipy_ckdtree"]

    th8 = next(r for r in d["threading"] if r["d"] == 8)
    kd8_1t = th8["1T"]["kdtree"]
    kd8_mt = th8["MT"]["kdtree"]
    pk8_mt = th8["MT"]["pykdtree"]

    return render_kpi_strip(
        [
            (
                "2D Radius · 1T Exact",
                f"{qt_r2:.2f} ms (QuadTree)",
                f"{sp_r2 / qt_r2:.1f}× vs. <code>scipy</code> ({sp_r2:.2f} ms); "
                f"<code>count</code> {rad2['kdtree_count']:.2f} ms",
                "#db2777",
            ),
            (
                "3D Parallel · Rayon MT",
                f"{kd3_mt:.2f} ms ({kd3_1t / kd3_mt:.1f}×)",
                f"<code>KdTree</code> MT is {sp3_mt / kd3_mt:.1f}× vs. "
                f"<code>scipy</code> MT ({sp3_mt:.2f} ms)",
                "#16a34a",
            ),
            (
                "2D Torus in ℝ¹⁰⁰ · 1T",
                f"{gt100:.2f} ms (fastest)",
                f"<code>GreedyTree</code> beats <code>scipy</code> ({sp100:.2f} ms) "
                "&amp; <code>pykdtree</code>",
                "#7c3aed",
            ),
            (
                "8D Parallel · Rayon MT",
                f"{kd8_mt:.2f} ms ({kd8_1t / kd8_mt:.1f}×)",
                f"<code>KdTree</code> MT matches <code>pykdtree</code> OpenMP ({pk8_mt:.2f} ms)",
                "#dc2626",
            ),
        ]
    )


def _build_tall_euclid_table(
    rows_raw: list[dict[str, Any]],
    dims: tuple[int, ...],
    *,
    footnote: str,
) -> str:
    """Build a compact, tall library-per-row table across selected dimensions."""
    by_d = {r["d"]: r for r in rows_raw if r["d"] in dims}
    ordered_dims = [d for d in dims if d in by_d]
    cols = [{"key": f"d{d}", "label": f"d = {d}", "swatch": False} for d in ordered_dims]

    ours_order = ("quadtree", "kdtree", "splittree", "covertree", "greedytree")
    ext_order = (
        "pykdtree",
        "scipy_ckdtree",
        "sklearn_kdtree",
        "sklearn_balltree",
        "pykeops",
        "numpy_brute",
    )
    present = {k for r in by_d.values() for k in r["methods"]}

    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    def _add_group(title: str, keys: tuple[str, ...]) -> None:
        nonlocal ref_idx, data_count
        active = [k for k in keys if k in present]
        if not active:
            return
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
            if k == "scipy_ckdtree":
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

    _add_group("spatial-trees (1T, f64)", ours_order)
    _add_group("External baselines (1T, f64)", ext_order)

    return render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="ms (query)",
        footnote=footnote,
    )


def render_euclid_primary(
    section_key: str,
    title_prefix: str,
    takeaway: str,
    *,
    dims: tuple[int, ...] = (2, 3, 4, 6),
    chart_keys: tuple[str, ...] = (
        "kdtree",
        "splittree",
        "covertree",
        "greedytree",
        "pykdtree",
        "scipy_ckdtree",
        "sklearn_kdtree",
        "pykeops",
    ),
    x_title: str = "Ambient Euclidean dimension d",
) -> str:
    """Primary view for an Euclidean dataset tab: takeaway + tight tall table + 1 scaling plot."""
    rows_raw = _data()[section_key]
    sub_rows = [r for r in rows_raw if r["d"] in dims]
    n_val = sub_rows[0]["n"]
    m_val = sub_rows[0]["m"]
    tbl = _build_tall_euclid_table(
        sub_rows,
        dims,
        footnote=f"n={n_val:,}, m={m_val}, k=10 (1T).",
    )
    present = {k for r in sub_rows for k in r["methods"]}
    series = [
        (k, [r["methods"][k]["query_ms"] if k in r["methods"] else None for r in sub_rows])
        for k in chart_keys
        if k in present
    ]
    x_labels = [f"d={r['d']}" for r in sub_rows]
    svg = render_scaling_chart(
        f"{title_prefix} — Exact k-NN Query Latency (1T, k=10)",
        x_labels,
        series,
        x_title=x_title,
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=210,
    )
    return render_takeaway(takeaway) + tbl + svg


def render_euclid_deep_dive(
    section_key: str,
    title_prefix: str,
    *,
    high_dims: tuple[int, ...] = (8, 12, 16),
    stack_dim: int = 6,
) -> str:
    """Progressive-disclosure drawer: higher ambient dims table + Build/Query stacked bar."""
    rows_raw = _data()[section_key]
    parts: list[str] = []
    sub_hi = [r for r in rows_raw if r["d"] in high_dims]
    if sub_hi:
        parts.append(
            _build_tall_euclid_table(
                sub_hi,
                high_dims,
                footnote=f"Higher ambient dims (n={sub_hi[0]['n']:,}, m={sub_hi[0]['m']}, k=10).",
            )
        )
    target = next((r for r in rows_raw if r["d"] == stack_dim), rows_raw[-1])
    bar_order = (
        "quadtree",
        "kdtree",
        "splittree",
        "covertree",
        "greedytree",
        "pykdtree",
        "scipy_ckdtree",
        "sklearn_kdtree",
        "sklearn_balltree",
        "pykeops",
    )
    stack_rows = [
        (k, target["methods"][k]["build_ms"], target["methods"][k]["query_ms"])
        for k in bar_order
        if k in target["methods"]
    ]
    stack_rows.sort(key=lambda item: item[1] + item[2])
    parts.append(
        render_stacked_bar_chart(
            f"{title_prefix} at d={target['d']} — Build + Query Breakdown (1T)",
            stack_rows,
            width=680,
        )
    )
    return "".join(parts)


def render_anisotropic_primary() -> str:
    """Compact tall table + Build/Query bar for anisotropic skewed clouds."""
    rows_raw = _data()["exact_anisotropic"]
    by_d = {r["d"]: r for r in rows_raw}
    dims = [r["d"] for r in rows_raw]
    cols = [{"key": f"d{d}", "label": f"d = {d}", "swatch": False} for d in dims]

    ours = ("kdtree_sliding", "kdtree_median", "splittree", "covertree", "greedytree")
    ext = ("scipy_ckdtree", "sklearn_kdtree")
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for g_title, keys in (("spatial-trees (1T)", ours), ("External baselines (1T)", ext)):
        table_rows.append({"group": g_title})
        for k in keys:
            vals: dict[str, float | None] = {}
            tips: dict[str, str] = {}
            for d in dims:
                m = by_d[d]["methods"].get(k)
                vals[f"d{d}"] = m["query_ms"] if m else None
                if m:
                    h_txt = f" · height {m['height']}" if "height" in m else ""
                    tips[f"d{d}"] = f"build {m['build_ms']:.2f} ms{h_txt}"
            if k == "scipy_ckdtree":
                ref_idx = data_count
            data_count += 1
            table_rows.append({"label": _lib_label(k), "lib_key": k, "values": vals, "tips": tips})

    tbl = render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="ms (query)",
        footnote="10³× axis span + exponential tail (n=10,000, m=512).",
    )
    t8 = rows_raw[-1]
    bar_rows = [
        (k, t8["methods"][k]["build_ms"], t8["methods"][k]["query_ms"])
        for k in (*ours, *ext)
        if k in t8["methods"]
    ]
    bar_rows.sort(key=lambda item: item[1] + item[2])
    svg = render_stacked_bar_chart(
        f"Anisotropic Skewed Cloud at d={t8['d']} — Build + Query (1T)",
        bar_rows,
        width=680,
    )
    takeaway = render_takeaway(
        "Under 10³× axis elongation and exponential tails, both <code>KdTree</code> split rules "
        "outpace <code>scipy.cKDTree</code> while keeping compact depth (hover for tree height)."
    )
    return takeaway + tbl + svg


def render_non_lp_primary() -> str:
    """Compact tall table + CoverTree vs GreedyTree bar across non-Lp metric spaces."""
    rows_raw = _data()["exact_non_lp"]
    cols = [
        {"key": "covertree", "label": "CoverTree"},
        {"key": "greedytree", "label": "GreedyTree"},
        {"key": "sklearn_balltree", "label": "sklearn.BallTree"},
    ]
    table_rows: list[dict[str, Any]] = []
    for r in rows_raw:
        m = r["methods"]
        vals = {c["key"]: m[c["key"]]["query_ms"] if c["key"] in m else None for c in cols}
        tips = {
            c["key"]: (
                f"build {m[c['key']]['build_ms']:.2f} ms (IQR {m[c['key']]['query_iqr_ms']:.2f})"
            )
            for c in cols
            if c["key"] in m
        }
        table_rows.append(
            {
                "label": f"<code>{r['metric']}</code>",
                "sub": r["domain"],
                "values": vals,
                "tips": tips,
            }
        )
    tbl = render_heat_table(
        row_header="Metric",
        columns=cols,
        rows=table_rows,
        orient="rows",
        ref_key="covertree",
        ref_label="CoverTree",
        unit="ms (query)",
        footnote="n=4,000, m=256, k=10 (1T); BallTree lacks angular cosine, Hellinger, and JS.",
    )
    pair_rows = []
    for r in rows_raw:
        ct_q = r["methods"]["covertree"]["query_ms"]
        gt_q = r["methods"]["greedytree"]["query_ms"]
        pair_rows.append((r["metric"], ct_q, gt_q, f"({ct_q / gt_q:.2f}×)"))
    svg = render_paired_bar_chart(
        "Non-Lp Metric Spaces — CoverTree (light) vs. GreedyTree (solid)",
        pair_rows,
        pair_labels=("CoverTree", "GreedyTree"),
        width=680,
    )
    takeaway = render_takeaway(
        "<code>GreedyTree</code> leads on low-intrinsic spherical geodesics "
        "(<code>haversine</code>), while <code>CoverTree</code> builds 10–50× faster and "
        "leads on higher-dimensional simplex/sphere metrics."
    )
    return takeaway + tbl + svg


def render_radius_primary() -> str:
    """Compact tall table + paired bar chart for fixed-radius (d=2, 3, 6) & count_radius."""
    rows_raw = _data()["radius"]
    by_d = {r["d"]: r for r in rows_raw}
    dims = [r["d"] for r in rows_raw]
    cols = [{"key": f"d{d}", "label": f"d = {d}", "swatch": False} for d in dims]

    ours = (
        "quadtree_radius",
        "kdtree_radius",
        "splittree_radius",
        "covertree_radius",
        "greedytree_radius",
        "kdtree_count",
    )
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
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="ms",
        footnote=f"Calibrated radii: {deg_note}.",
    )
    r3 = by_d[dims[1]]["methods"]
    r_hi = by_d[dims[-1]]["methods"]
    bar_keys = [k for k in (*ours, *ext) if k in r3 and k in r_hi]
    pair_rows = [(k, r3[k], r_hi[k], "") for k in bar_keys]
    svg = render_paired_bar_chart(
        f"Fixed-Radius Search — d={dims[1]} (light) vs. d={dims[-1]} (solid), 1T",
        pair_rows,
        pair_labels=(f"d = {dims[1]}", f"d = {dims[-1]}"),
        width=680,
    )
    takeaway = render_takeaway(
        "<code>QuadTree</code> (2D) and <code>KdTree</code> (3D) beat "
        "<code>scipy.cKDTree.query_ball_point</code> while returning contiguous CSR arrays; "
        "<code>count_radius</code> avoids neighbor allocation via whole-box acceptance."
    )
    return takeaway + tbl + svg


def render_threading_primary() -> str:
    """Compact tall table (d=2, 3, 6, 8) showing MT query ms + speedup vs 1T."""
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

    ours = ("kdtree", "covertree", "greedytree")
    ext = ("pykdtree", "scipy_ckdtree")
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for g_title, keys in (("spatial-trees (Rayon MT)", ours), ("External baselines (MT)", ext)):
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
                    tips[f"d{d}"] = f"1T: {v1:.2f} ms → MT: {vm:.2f} ms ({v1 / vm:.1f}× speedup)"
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
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree (MT)",
        unit="ms (MT)",
        footnote="n=25,000, m=2,048, k=16; muted tag = speedup vs. own 1T run.",
    )
    r6 = by_d.get(6, rows_raw[-1])
    pair_rows = [
        (k, r6["1T"][k], r6["MT"][k], f"({r6['1T'][k] / r6['MT'][k]:.1f}×)")
        for k in (*ours, *ext)
        if k in r6["1T"] and k in r6["MT"]
    ]
    svg = render_paired_bar_chart(
        f"1T (light) vs. Multi-Threaded (solid) at d={r6['d']} (n=25k, m=2,048, k=16)",
        pair_rows,
        pair_labels=("1 Thread", "All Cores (MT)"),
        width=680,
    )
    takeaway = render_takeaway(
        "With <code>--features parallel</code>, Rayon scales <code>KdTree</code> 8.8×–16.7× "
        "(and metric trees up to 20×), beating <code>scipy.cKDTree</code> MT at every dimension "
        "and matching <code>pykdtree</code> OpenMP by d = 8."
    )
    return takeaway + tbl + svg


def render_layout_leaf_primary() -> str:
    """Compact tall table + curve for KdTree layout x leaf_size at d=3."""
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
        columns=cols,
        rows=table_rows,
        orient="rows",
        ref_key="dfs",
        ref_label="dfs",
        unit="ms (query)",
        footnote="Static KdTree (n=64,000, m=2,000, d=3, k=10, 1T).",
    )
    x_labels = [f"L={r['leaf_size']}" for r in rows_raw]
    svg = render_scaling_chart(
        "KdTree Query Latency Across leaf_size and Arena Layout (n=64k, d=3, 1T)",
        x_labels,
        [
            ("kdtree", [r["layouts"]["dfs"]["query_ms"] for r in rows_raw]),
            ("splittree", [r["layouts"]["bfs"]["query_ms"] for r in rows_raw]),
            ("nn_descent", [r["layouts"]["veb"]["query_ms"] for r in rows_raw]),
        ],
        x_title="Maximum leaf size",
        log_y=False,
        width=680,
        plot_height=190,
        subtitle="Red = dfs · Orange = bfs · Green = vEB cache-oblivious layout",
    )
    takeaway = render_takeaway(
        "<code>leaf_size=16</code> sits at the query minimum in 3D: smaller leaves raise traversal "
        "overhead while <code>leaf_size=64</code> pays longer linear leaf scans."
    )
    return takeaway + tbl + svg


def render_memory_primary(regime_key: str) -> str:
    """Compact tall memray table + Memory-vs-Latency scatter plot."""
    reg = _data()["memory"][regime_key]
    methods = reg["methods"]
    ours = ("quadtree", "kdtree", "splittree", "covertree", "greedytree", "nn_descent")
    ext = ("scipy_ckdtree", "pykdtree", "sklearn_kdtree", "sklearn_balltree", "pynndescent")
    input_mb = next(iter(methods.values()))["input_mb"]

    cols = [
        {"key": "retained_mb", "label": "Retained (MB)", "swatch": False},
        {"key": "peak_mb", "label": "Peak (MB)", "swatch": False, "show_rel": False},
        {"key": "query_ms", "label": "Query (ms)", "swatch": False, "pill": "1T"},
    ]
    table_rows: list[dict[str, Any]] = []
    ref_idx: int | None = None
    data_count = 0

    for g_title, keys in (("spatial-trees (owned coords)", ours), ("External baselines", ext)):
        active = [k for k in keys if k in methods]
        if not active:
            continue
        table_rows.append({"group": g_title})
        for k in active:
            m = methods[k]
            peak_x = m["peak_mb"] / max(m["retained_mb"], 1e-6)
            if k == "scipy_ckdtree":
                ref_idx = data_count
            data_count += 1
            table_rows.append(
                {
                    "label": _lib_label(k),
                    "lib_key": k,
                    "values": {
                        "retained_mb": m["retained_mb"],
                        "peak_mb": m["peak_mb"],
                        "query_ms": m["query_ms"],
                    },
                    "tips": {
                        "retained_mb": (
                            f"{m['bytes_per_point']:.0f} B/pt (excludes {input_mb:.2f} MB input)"
                        ),
                        "peak_mb": f"{peak_x:.2f}× retained · build {m['build_ms']:.2f} ms",
                        "query_ms": f"build {m['build_ms']:.2f} ms · query {m['query_ms']:.2f} ms",
                    },
                }
            )

    tbl = render_heat_table(
        row_header="Index",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=ref_idx,
        ref_label="scipy.cKDTree",
        unit="MB / ms",
        footnote=f"Raw float64 input = {input_mb:.2f} MB (pre-allocated before memray).",
    )
    scatter_pts = [
        (k, methods[k]["retained_mb"], methods[k]["query_ms"])
        for k in (*ours, *ext)
        if k in methods
    ]
    svg = render_tradeoff_scatter(
        f"{reg['label']} — Retained Heap vs. Query Latency (1T)",
        scatter_pts,
        width=680,
        plot_height=210,
    )
    takeaway = render_takeaway(
        "<code>spatial-trees</code> owns a permuted <code>float64</code> coordinate copy "
        f"({input_mb:.2f} MB here) for contiguous leaf scans, while "
        "<code>scipy</code>/<code>pykdtree</code> borrow the caller's array without copying."
    )
    return takeaway + tbl + svg


def render_memory_bars(regime_key: str) -> str:
    """Progressive-disclosure drawer: Retained vs Peak Build paired bar chart."""
    reg = _data()["memory"][regime_key]
    methods = reg["methods"]
    bar_rows = [
        (
            k,
            methods[k]["retained_mb"],
            methods[k]["peak_mb"],
            f"({methods[k]['bytes_per_point']:.0f} B/pt)",
        )
        for k in sorted(methods, key=lambda x: methods[x]["retained_mb"])
    ]
    return render_paired_bar_chart(
        f"{reg['label']} — Retained Index (light) vs. Peak Build Allocation (solid)",
        bar_rows,
        pair_labels=("Retained index (MB)", "Peak build heap (MB)"),
        unit="MB",
        width=680,
    )


def render_approx_tab(dim: int) -> str:
    """Compact Recall@10 vs Latency Pareto plot + operating-point summary table."""
    entry = next(r for r in _data()["approx_highd"] if r["d"] == dim)
    exact = entry["exact_ref"]
    series = entry["series"]

    curves: list[tuple[str, list[tuple[float, float, str]]]] = []
    for key in ("nn_descent", "kdtree_eps", "greedytree_eps", "pynndescent"):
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
        plot_height=210,
    )

    cols = [
        {"key": "query_ms", "label": "Query (ms)", "swatch": False, "lower_better": True},
        {
            "key": "recall_pct",
            "label": "Recall@10",
            "swatch": False,
            "lower_better": False,
            "precision": 1,
            "suffix": "%",
            "show_rel": False,
        },
        {
            "key": "build_ms",
            "label": "Build (ms)",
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
    for key in ("nn_descent", "pynndescent", "kdtree_eps", "greedytree_eps"):
        if key not in series:
            continue
        pts = series[key]["points"]
        b_ms = series[key]["build_ms"]
        # Pick 2 informative operating points (balanced + high-recall) to keep table compact.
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
        footnote=f"d={dim} in-distribution clusters (24 centers, σ=1.2); 1T.",
    )
    takeaway = render_takeaway(
        f"At d={dim}, <code>NNDescent</code> reaches 98.5%–99.9% recall without JIT warm-up; "
        f"exact <code>KdTree</code> ({exact['kdtree_query_ms']:.1f} ms) stays competitive on "
        "clusters while <code>pynndescent</code> leads query speed at ~90–96% recall."
    )
    return takeaway + tbl + pareto_svg


def render_rust_crates_table() -> str:
    """Compact tall table for pure-Rust crate comparison."""
    rows_raw = _data()["rust_crates"]
    dims = [r["d"] for r in rows_raw]
    cols = [{"key": f"d{d}", "label": f"d = {d}", "swatch": False} for d in dims]
    keys = ("spatial_trees", "kiddo", "rstar")
    table_rows: list[dict[str, Any]] = []
    for k in keys:
        vals = {f"d{r['d']}": r[k]["query_ms"] for r in rows_raw}
        tips = {f"d{r['d']}": f"build {r[k]['build_ms']:.2f} ms" for r in rows_raw}
        pill = {"spatial_trees": "dyn d", "kiddo": "const D", "rstar": "R*-tree"}[k]
        table_rows.append(
            {"label": _lib_label(k), "lib_key": k, "pill": pill, "values": vals, "tips": tips}
        )
    return render_heat_table(
        row_header="Crate",
        columns=cols,
        rows=table_rows,
        orient="cols",
        ref_row_idx=1,
        ref_label="kiddo 5.3",
        unit="ms (query)",
        footnote="n=10,000 uniform, m=512, k=10, Rust --release (1T, f64).",
    )


def render_rust_crates_bar() -> str:
    """Progressive-disclosure Build+Query stacked bar for Rust crates at d=8."""
    r8 = next(r for r in _data()["rust_crates"] if r["d"] == 8)
    bar_rows = [
        (k, r8[k]["build_ms"], r8[k]["query_ms"]) for k in ("spatial_trees", "kiddo", "rstar")
    ]
    return render_stacked_bar_chart(
        "Pure-Rust Crates at d=8 — Build + Query Breakdown (1T)",
        bar_rows,
        width=680,
    )
