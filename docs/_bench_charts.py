"""Reusable heat-colored benchmark tables and rich SVG charts for documentation."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

# Canonical visual identity per library across tables, swatches, and plots.
LIB_META: dict[str, dict[str, Any]] = {
    "kdtree": {
        "label": "KdTree",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "kdtree_borrow": {
        "label": "KdTree (borrow)",
        "color": "#ef4444",
        "dash": "4 2",
        "marker": "circle",
        "ours": True,
    },
    "kdtree_sliding": {
        "label": "KdTree (slide)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "kdtree_median": {
        "label": "KdTree (median)",
        "color": "#f97316",
        "dash": "4 2",
        "marker": "square",
        "ours": True,
    },
    "kdtree_eps": {
        "label": "KdTree (1+ε)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "kdtree_radius": {
        "label": "KdTree radius",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "kdtree_count": {
        "label": "KdTree count",
        "color": "#991b1b",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "splittree": {
        "label": "SplitTree",
        "color": "#ea580c",
        "dash": "",
        "marker": "square",
        "ours": True,
    },
    "splittree_radius": {
        "label": "SplitTree radius",
        "color": "#ea580c",
        "dash": "",
        "marker": "square",
        "ours": True,
    },
    "quadtree": {
        "label": "QuadTree",
        "color": "#db2777",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "quadtree_radius": {
        "label": "QuadTree radius",
        "color": "#db2777",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "covertree": {
        "label": "CoverTree",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "covertree_radius": {
        "label": "CoverTree radius",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "greedytree": {
        "label": "GreedyTree",
        "color": "#7c3aed",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "greedytree_eps": {
        "label": "GreedyTree (1+ε)",
        "color": "#7c3aed",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "greedytree_radius": {
        "label": "GreedyTree radius",
        "color": "#7c3aed",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "nn_descent": {
        "label": "NNDescent",
        "color": "#16a34a",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "spatial_trees": {
        "label": "spatial_trees::KdTree",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "scipy_ckdtree": {
        "label": "scipy.cKDTree",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "scipy_ball": {
        "label": "scipy ball_point",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "pykdtree": {
        "label": "pykdtree",
        "color": "#0284c7",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "sklearn_kdtree": {
        "label": "sklearn.KDTree",
        "color": "#ca8a04",
        "dash": "6 3",
        "marker": "diamond",
        "ours": False,
    },
    "sklearn_balltree": {
        "label": "sklearn.BallTree",
        "color": "#b45309",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "sklearn_ball_radius": {
        "label": "sklearn.BallTree",
        "color": "#b45309",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "pynndescent": {
        "label": "pynndescent",
        "color": "#4f46e5",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "pykeops": {
        "label": "PyKeOps CPU",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "numpy_brute": {
        "label": "NumPy brute",
        "color": "#94a3b8",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "kiddo": {
        "label": "kiddo 5.3",
        "color": "#0284c7",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "rstar": {
        "label": "rstar 0.12",
        "color": "#ca8a04",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "bh_order0": {
        "label": "BH order 0 (centroid)",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "bh_order2": {
        "label": "BH order 2 (quadratic)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "gauss_bh2": {
        "label": "BH order 2 (Gaussian)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "invsq_bh2": {
        "label": "BH order 2 (InvSquare)",
        "color": "#ea580c",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "mreach_kd": {
        "label": "MutualReach (k=5)",
        "color": "#ea580c",
        "dash": "",
        "marker": "square",
        "ours": True,
    },
    "segtree": {
        "label": "SegmentTree",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "ivtree": {
        "label": "IntervalTree",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "btree_scan": {
        "label": "BTree scan",
        "color": "#7c3aed",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "btree_count": {
        "label": "BTree count",
        "color": "#ea580c",
        "dash": "",
        "marker": "square",
        "ours": True,
    },
    "numpy_sum": {
        "label": "NumPy slice sum",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "numpy_stab": {
        "label": "NumPy mask stab",
        "color": "#94a3b8",
        "dash": "2 3",
        "marker": "square",
        "ours": False,
    },
    "numpy_mask": {
        "label": "NumPy 2D mask",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "bisect_count": {
        "label": "stdlib bisect",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "pypi_ivtree": {
        "label": "PyPI intervaltree",
        "color": "#ca8a04",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "sortedlist": {
        "label": "SortedList",
        "color": "#4f46e5",
        "dash": "6 3",
        "marker": "diamond",
        "ours": False,
    },
    "nx_spring": {
        "label": "networkx.spring_layout",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "prim_mst": {
        "label": "prim_mst (O(n²))",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": True,
    },
    "fast_hdbscan": {
        "label": "fast-hdbscan (f32)",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "direct_o2": {
        "label": "Direct O(n²)",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "spatial_btree": {
        "label": "SpatialBTree (dynamic)",
        "color": "#dc2626",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "quadtree_rs": {
        "label": "quadtree_rs 0.1",
        "color": "#64748b",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "st_hdbscan": {
        "label": "spatial-trees HDBSCAN",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "st_mst_mr": {
        "label": "spatial-trees MR-MST",
        "color": "#ea580c",
        "dash": "",
        "marker": "square",
        "ours": True,
    },
    "sklearn_hdbscan": {
        "label": "sklearn.HDBSCAN",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "triangle",
        "ours": False,
    },
    "scipy_dense_mst": {
        "label": "SciPy dense MST",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "fmm_order0": {
        "label": "FMM order 0",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "fmm_order1": {
        "label": "FMM order 1",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "scipy_kde": {
        "label": "scipy.gaussian_kde",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "circle",
        "ours": False,
    },
    "sklearn_kde": {
        "label": "sklearn.KernelDensity",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "ms_flat_kd": {
        "label": "KdTree flat-ball MS",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "ms_blur_gauss": {
        "label": "Blurring Gaussian MS",
        "color": "#7c3aed",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "ms_blur_flat": {
        "label": "Blurring flat-ball MS",
        "color": "#ea580c",
        "dash": "",
        "marker": "square",
        "ours": True,
    },
    "ms_bin_gauss": {
        "label": "Gaussian MS (binned)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "ms_bin_flat": {
        "label": "KdTree flat-ball MS (binned)",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "sklearn_ms_all": {
        "label": "sklearn.MeanShift (all)",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "sklearn_ms_bin": {
        "label": "sklearn.MeanShift (binned)",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "diamond",
        "ours": False,
    },
    "st_greedy_spanner": {
        "label": "t_spanner (greedy)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "pruned_spanner": {
        "label": "t_spanner (pruned)",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "wspd_spanner": {
        "label": "t_spanner (wspd)",
        "color": "#ea580c",
        "dash": "4 2",
        "marker": "diamond",
        "ours": True,
    },
    "delaunay_spanner": {
        "label": "scipy.Delaunay (2D)",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "greedy_spanner": {
        "label": "Naive greedy (Python)",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "square",
        "ours": False,
    },
    "spatial_btree_b16": {
        "label": "SpatialBTree (B=16)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "spatial_btree_b32": {
        "label": "SpatialBTree (B=32)",
        "color": "#0d9488",
        "dash": "",
        "marker": "diamond",
        "ours": True,
    },
    "ckdtree_rebuild": {
        "label": "scipy.cKDTree rebuild",
        "color": "#2563eb",
        "dash": "6 3",
        "marker": "square",
        "ours": False,
    },
    "greedy_perm_exact": {
        "label": "greedy_permutation (exact)",
        "color": "#dc2626",
        "dash": "",
        "marker": "circle",
        "ours": True,
    },
    "greedy_perm_approx": {
        "label": "greedy_permutation (1.1×)",
        "color": "#0d9488",
        "dash": "",
        "marker": "triangle",
        "ours": True,
    },
    "numpy_fps": {
        "label": "NumPy Gonzalez FPS",
        "color": "#64748b",
        "dash": "2 3",
        "marker": "square",
        "ours": False,
    },
}


def load_results(name: str = "proximity") -> dict[str, Any]:
    """Load verified benchmark JSON snapshot from `benchmarks/results/<name>.json`."""
    path = Path("benchmarks/results") / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _meta(key: str) -> dict[str, Any]:
    return LIB_META.get(
        key,
        {"label": key, "color": "#475569", "dash": "", "marker": "circle", "ours": False},
    )


def _fmt_num(val: float, precision: int = 2) -> str:
    if val >= 100.0:
        return f"{val:.1f}"
    if val >= 10.0:
        return f"{val:.{min(precision, 2)}f}"
    return f"{val:.{precision}f}"


def _marker_svg(kind: str, cx: float, cy: float, color: str, r: float = 3.6) -> str:
    if kind == "square":
        s = r * 1.7
        return (
            f'<rect x="{cx - s / 2:.1f}" y="{cy - s / 2:.1f}" width="{s:.1f}" height="{s:.1f}" '
            f'fill="{color}" stroke="#ffffff" stroke-width="0.9"/>'
        )
    if kind == "diamond":
        d = r * 1.25
        pts = (
            f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} "
            f"{cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}"
        )
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.9"/>'
    if kind == "triangle":
        h = r * 1.25
        pts = (
            f"{cx:.1f},{cy - h:.1f} {cx + h:.1f},{cy + h * 0.85:.1f} "
            f"{cx - h:.1f},{cy + h * 0.85:.1f}"
        )
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.9"/>'
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
        f'fill="{color}" stroke="#ffffff" stroke-width="0.9"/>'
    )


def render_takeaway(text: str) -> str:
    """Render a consistent 1-line summary anchor at the top of a benchmark tab."""
    return f'<div class="bm-takeaway">{text}</div>'


def render_kpi_strip(cards: list[tuple[str, str, str, str]]) -> str:
    """Render a 4-column headline summary card strip."""
    parts = ['<div class="bm-kpi-grid">']
    for kicker, value, detail, accent in cards:
        parts.append(
            f'<div class="bm-kpi-card" style="--bm-accent:{accent};">'
            f'<div class="bm-kpi-kicker">{html.escape(kicker)}</div>'
            f'<div class="bm-kpi-value">{html.escape(value)}</div>'
            f'<div class="bm-kpi-detail">{detail}</div>'
            "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _rel_arrow(
    val: float,
    ref: float,
    *,
    lower_better: bool = True,
    ref_label: str = "reference",
) -> tuple[str, str]:
    """Return `(compact_arrow_html, tooltip_summary)` relative to `ref`."""
    if val <= 0.0 or ref <= 0.0:
        return "", ""
    speedup = (ref / val) if lower_better else (val / ref)
    if speedup >= 1.08:
        word = "faster" if lower_better else "higher"
        return (
            '<span class="bm-arr bm-arr-up">▲</span>',
            f"{speedup:.2f}× {word} than {ref_label}",
        )
    if speedup <= 0.92:
        slow = 1.0 / speedup
        word = "slower" if lower_better else "lower"
        return (
            '<span class="bm-arr bm-arr-down">▼</span>',
            f"{slow:.2f}× {word} than {ref_label}",
        )
    return (
        '<span class="bm-arr bm-arr-eq">≈</span>',
        f"within 8% of {ref_label}",
    )


def _heat_class(val: float, best: float, *, lower_better: bool = True) -> tuple[str, bool]:
    if best <= 0.0 or val <= 0.0:
        return "", False
    ratio = (val / best) if lower_better else (best / val)
    if ratio <= 1.008:
        return "bm-best", True
    return "", False


def render_th(main_html: str, unit_text: str | None = None) -> str:
    """Render a table header cell with an explicit unit sub-label at the top of the column."""
    if not unit_text:
        return f"<th>{main_html}</th>"
    return (
        f'<th><span class="bm-th-main">{main_html}</span>'
        f'<span class="bm-th-unit">{html.escape(unit_text)}</span></th>'
    )


def render_heat_table(
    *,
    row_header: str,
    columns: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    unit: str = "ms",
    row_unit: str | None = None,
    col_unit: str | None = None,
    ref_key: str | None = None,
    ref_row_idx: int | None = None,
    ref_label: str = "reference",
    orient: str = "cols",
    lower_better: bool = True,
    precision: int = 2,
    footnote: str = "",
) -> str:
    """Render a compact, tall-friendly heat-shaded HTML table with hover tooltips.

    Supports group divider rows (`{"group": "..."}`), library color swatches on row
    headers, explicit per-column unit labels (`col["unit"]` / `col_unit`), quiet
    relative comparison arrows (`▲`/`▼`/`≈`), and detailed cell hover tooltips
    (`row["tips"][col_key]`).
    """
    n_cols_total = 1 + len(columns)
    parts = ['<div class="bm-table-wrap"><table class="bm-table"><thead><tr>']
    parts.append(render_th(html.escape(row_header), row_unit))
    for col in columns:
        key = col["key"]
        has_swatch = col.get("swatch", orient == "rows")
        meta = _meta(col.get("lib_key", key))
        label = col.get("label", meta["label"])
        swatch = (
            f'<span class="bm-swatch" style="background:{meta["color"]};"></span>'
            if has_swatch
            else ""
        )
        pill_html = ""
        if col.get("pill"):
            p_cls = col.get("pill_class", "bm-pill")
            pill_html += f'<span class="bm-pill {p_cls}">{html.escape(col["pill"])}</span>'
        if orient == "rows" and ref_key is not None and key == ref_key:
            pill_html += '<span class="bm-pill bm-pill-ref">ref</span>'
        c_unit = col.get("unit", col_unit if col_unit is not None else unit)
        parts.append(render_th(f"{swatch}{html.escape(label)}{pill_html}", c_unit))
    parts.append("</tr></thead><tbody>")

    data_rows = [r for r in rows if "group" not in r]
    col_best: dict[str, float | None] = {}
    col_ref: dict[str, float | None] = {}
    if orient == "cols":
        for col in columns:
            key = col["key"]
            c_low = col.get("lower_better", lower_better)
            c_vals = [
                r["values"].get(key)
                for r in data_rows
                if key not in r.get("exclude_best", ())
                and r["values"].get(key) is not None
                and math.isfinite(r["values"][key])
            ]
            col_best[key] = (min(c_vals) if c_low else max(c_vals)) if c_vals else None
            if ref_row_idx is not None and 0 <= ref_row_idx < len(data_rows):
                col_ref[key] = data_rows[ref_row_idx]["values"].get(key)
            else:
                col_ref[key] = None

    data_idx = -1
    for row in rows:
        if "group" in row:
            parts.append(
                f'<tr class="bm-group-row"><td colspan="{n_cols_total}">'
                f"{html.escape(row['group'])}</td></tr>"
            )
            continue

        data_idx += 1
        vals: dict[str, float | None] = row["values"]
        subs: dict[str, str] = row.get("subs", {})
        tips: dict[str, str] = row.get("tips", {})
        exclude_best: set[str] = set(row.get("exclude_best", ()))

        row_best: float | None = None
        row_ref: float | None = None
        if orient == "rows":
            candidates = [
                v
                for k, v in vals.items()
                if v is not None and math.isfinite(v) and k not in exclude_best
            ]
            if candidates:
                row_best = min(candidates) if lower_better else max(candidates)
            row_ref = vals.get(ref_key) if ref_key is not None else None

        row_swatch = ""
        row_ours = False
        if row.get("lib_key"):
            rm = _meta(row["lib_key"])
            row_swatch = f'<span class="bm-swatch" style="background:{rm["color"]};"></span>'
            row_ours = bool(rm["ours"])
        row_pill = ""
        if row.get("pill"):
            p_cls = row.get("pill_class", "bm-pill")
            row_pill += f'<span class="bm-pill {p_cls}">{html.escape(row["pill"])}</span>'
        if orient == "cols" and ref_row_idx is not None and data_idx == ref_row_idx:
            row_pill += '<span class="bm-pill bm-pill-ref">ref</span>'
        sub_row = f'<span class="bm-sub">{row["sub"]}</span>' if row.get("sub") else ""
        head_cls = "bm-row-head bm-row-ours" if row_ours else "bm-row-head"
        row_tip = f' title="{html.escape(row["tip"])}"' if row.get("tip") else ""
        parts.append(
            f'<tr><td class="{head_cls}"{row_tip}>'
            f"{row_swatch}{row['label']}{row_pill}{sub_row}</td>"
        )

        for col in columns:
            key = col["key"]
            v = vals.get(key)
            if v is None or not math.isfinite(v):
                na_tip = f' title="{html.escape(tips[key])}"' if key in tips else ""
                parts.append(f'<td class="bm-na"{na_tip}>—</td>')
                continue

            c_low = col.get("lower_better", lower_better)
            c_prec = col.get("precision", precision)
            c_suf = col.get("suffix", "")
            c_heat = col.get("heat", True)

            best_val = row_best if orient == "rows" else col_best.get(key)
            if c_heat and best_val is not None and key not in exclude_best:
                cls, _ = _heat_class(v, best_val, lower_better=c_low)
            else:
                cls = ""

            rel_tip = ""
            if orient == "rows":
                if row_ref is not None and key != ref_key and key not in exclude_best:
                    _, rel_tip = _rel_arrow(v, row_ref, lower_better=c_low, ref_label=ref_label)
            else:
                cr = col_ref.get(key)
                if (
                    col.get("show_rel", True)
                    and cr is not None
                    and data_idx != ref_row_idx
                    and key not in exclude_best
                ):
                    _, rel_tip = _rel_arrow(v, cr, lower_better=c_low, ref_label=ref_label)

            tip_parts = [p for p in (tips.get(key, ""), rel_tip) if p]
            tip_attr = f' title="{html.escape(" · ".join(tip_parts))}"' if tip_parts else ""
            sub_cell = f'<span class="bm-sub">{subs[key]}</span>' if key in subs else ""
            parts.append(
                f'<td class="{cls}"{tip_attr}><span class="bm-val">'
                f"{_fmt_num(v, c_prec)}{html.escape(c_suf)}</span>{sub_cell}</td>"
            )
        parts.append("</tr>")

    parts.append("</tbody></table>")
    legend = (
        f"<span><strong>{html.escape(unit)}</strong> · bold = best in group · "
        "hover for details</span>"
    )
    extra = f"<span>{footnote}</span>" if footnote else ""
    parts.append(f'<div class="bm-table-foot">{legend}{extra}</div></div>')
    return "".join(parts)


def _log_ticks(y_min: float, y_max: float) -> list[float]:
    lo_exp = math.floor(math.log10(max(y_min, 1e-9)))
    hi_exp = math.ceil(math.log10(max(y_max, 1e-8)))
    ticks: list[float] = []
    for exp in range(lo_exp, hi_exp + 1):
        base = 10.0**exp
        for mult in (1.0, 2.0, 5.0):
            t = base * mult
            if y_min * 0.92 <= t <= y_max * 1.08:
                ticks.append(t)
    if len(ticks) < 3:
        ticks = [10.0**e for e in range(lo_exp, hi_exp + 1)]
    return ticks


def _fmt_tick(v: float) -> str:
    if v >= 100.0:
        return f"{v:.0f}"
    if v >= 1.0:
        return f"{v:g}"
    if v >= 0.01:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.0e}".replace("e-0", "e-")


def render_scaling_chart(
    title: str,
    x_labels: list[str],
    series: list[tuple[str, list[float | None]]],
    *,
    x_title: str = "",
    y_unit: str = "ms",
    log_y: bool = True,
    width: int = 720,
    plot_height: int = 230,
    subtitle: str = "Solid = spatial-trees · Dashed = external libraries · Dotted = brute-force",
) -> str:
    """Render a multi-series scaling chart with wrapped legend, markers, and optional log Y."""
    n_cols = 4 if len(series) >= 4 else max(len(series), 1)
    n_leg_rows = math.ceil(len(series) / n_cols)
    leg_top = 42
    leg_row_h = 18
    top = leg_top + n_leg_rows * leg_row_h + 12
    left, right, bottom = 62, 26, 46
    height = top + plot_height + bottom
    plot_w = width - left - right

    valid_vals = [v for _, ys in series for v in ys if v is not None and math.isfinite(v) and v > 0]
    if not valid_vals:
        valid_vals = [1.0]
    raw_min = min(valid_vals)
    raw_max = max(valid_vals)

    if log_y:
        lo_y = raw_min * 0.72
        hi_y = raw_max * 1.35
        log_lo = math.log10(lo_y)
        log_hi = math.log10(hi_y)
        ticks = _log_ticks(lo_y, hi_y)

        def _y(v: float) -> float:
            frac = (math.log10(max(v, lo_y)) - log_lo) / max(log_hi - log_lo, 1e-9)
            return top + plot_height * (1.0 - frac)
    else:
        lo_y = 0.0
        hi_y = raw_max * 1.15
        ticks = [hi_y * i / 4.0 for i in range(5)]

        def _y(v: float) -> float:
            return top + plot_height * (1.0 - v / max(hi_y, 1e-9))

    n_x = max(len(x_labels), 1)

    def _x(i: int) -> float:
        return left + (plot_w * i / max(n_x - 1, 1))

    aria = html.escape(f"{title} ({y_unit})")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{aria}" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="max-width:100%;height:auto;display:block;margin:0.55rem auto;'
        'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="16" y="21" font-family="Inter,system-ui,sans-serif" font-size="12.5" '
        f'font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="16" y="34" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        f'fill="#64748b">{html.escape(subtitle)}</text>',
    ]

    # Wrapped multi-row legend with stroke pattern + marker shape
    col_w = (width - 32.0) / n_cols
    for idx, (key, _) in enumerate(series):
        m = _meta(key)
        r_i, c_i = divmod(idx, n_cols)
        lx = 16.0 + c_i * col_w
        ly = leg_top + r_i * leg_row_h + 7.0
        dash_attr = f' stroke-dasharray="{m["dash"]}"' if m["dash"] else ""
        parts.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 20:.1f}" y2="{ly:.1f}" '
            f'stroke="{m["color"]}" stroke-width="2.2"{dash_attr}/>'
        )
        parts.append(_marker_svg(m["marker"], lx + 10.0, ly, m["color"], r=3.1))
        fw = "700" if m["ours"] else "500"
        parts.append(
            f'<text x="{lx + 25:.1f}" y="{ly + 3.2:.1f}" font-family="Inter,system-ui,sans-serif" '
            f'font-size="10" font-weight="{fw}" fill="#1e293b">{html.escape(m["label"])}</text>'
        )

    # Gridlines & Y ticks
    for tv in ticks:
        yy = _y(tv)
        if yy < top - 2 or yy > top + plot_height + 2:
            continue
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{yy + 3.2:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#64748b">'
            f"{_fmt_tick(tv)}</text>"
        )

    # Axes
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_height}" x2="{width - right}" y2="{top + plot_height}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )

    for i, lbl in enumerate(x_labels):
        xx = _x(i)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{top + plot_height}" '
            f'x2="{xx:.1f}" y2="{top + plot_height + 4}" stroke="#cbd5e1" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{top + plot_height + 16}" text-anchor="middle" '
            f'font-family="ui-monospace,monospace" font-size="10" fill="#334155">'
            f"{html.escape(lbl)}</text>"
        )
    if x_title:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
            f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b">'
            f"{html.escape(x_title)}</text>"
        )
    y_lbl = f"{y_unit} (log)" if log_y else y_unit
    parts.append(
        f'<text x="15" y="{top + plot_height / 2:.1f}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b" '
        f'transform="rotate(-90 15 {top + plot_height / 2:.1f})">{html.escape(y_lbl)}</text>'
    )

    # Curves (draw external first, spatial-trees on top)
    ordered = sorted(series, key=lambda item: _meta(item[0])["ours"])
    for key, ys in ordered:
        m = _meta(key)
        pts = [
            (_x(i), _y(v))
            for i, v in enumerate(ys)
            if v is not None and math.isfinite(v) and (v > 0 or not log_y)
        ]
        if not pts:
            continue
        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        dash_attr = f' stroke-dasharray="{m["dash"]}"' if m["dash"] else ""
        sw = "2.4" if m["ours"] else "1.8"
        parts.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{m["color"]}" '
            f'stroke-width="{sw}"{dash_attr}/>'
        )
        for px, py in pts:
            parts.append(_marker_svg(m["marker"], px, py, m["color"], r=3.5 if m["ours"] else 3.0))

    parts.append("</svg>")
    return "".join(parts)


def render_stacked_bar_chart(
    title: str,
    rows: list[tuple[str, float, float]],
    *,
    seg_labels: tuple[str, str] = ("Build", "Query"),
    unit: str = "ms",
    width: int = 720,
) -> str:
    """Render horizontal stacked bars (e.g. Build + Query) with library color accents."""
    label_w = 158
    right_pad = 112
    bar_max = width - label_w - right_pad
    row_h = 28
    top = 52
    height = top + len(rows) * row_h + 14
    max_tot = max((a + b for _, a, b in rows), default=1.0)
    max_tot = max(max_tot, 1e-9)

    aria = html.escape(f"{title} stacked bar chart ({unit})")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{aria}" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="max-width:100%;height:auto;display:block;margin:0.55rem auto;'
        'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="16" y="21" font-family="Inter,system-ui,sans-serif" font-size="12.5" '
        f'font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        '<rect x="16" y="30" width="12" height="9" rx="2" fill="#475569" opacity="0.34"/>'
        f'<text x="33" y="38" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        f'fill="#475569">{html.escape(seg_labels[0])} (light)</text>'
        '<rect x="118" y="30" width="12" height="9" rx="2" fill="#475569" opacity="0.92"/>'
        f'<text x="135" y="38" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        f'fill="#475569">{html.escape(seg_labels[1])} (solid)</text>',
    ]
    for idx, (key, a_val, b_val) in enumerate(rows):
        m = _meta(key)
        y = top + idx * row_h
        w_a = (a_val / max_tot) * bar_max
        w_b = (b_val / max_tot) * bar_max
        fw = "700" if m["ours"] else "500"
        parts.append(
            f'<text x="{label_w - 10}" y="{y + 14}" text-anchor="end" '
            f'font-family="Inter,system-ui,sans-serif" font-size="10.5" font-weight="{fw}" '
            f'fill="#1e293b">{html.escape(m["label"])}</text>'
        )
        if w_a > 0.4:
            parts.append(
                f'<rect x="{label_w}" y="{y + 3}" width="{w_a:.1f}" height="15" rx="2" '
                f'fill="{m["color"]}" opacity="0.32"/>'
            )
        if w_b > 0.4:
            parts.append(
                f'<rect x="{label_w + w_a:.1f}" y="{y + 3}" width="{max(w_b, 2.0):.1f}" '
                f'height="15" rx="2" fill="{m["color"]}" opacity="0.90"/>'
            )
        tot = a_val + b_val
        parts.append(
            f'<text x="{label_w + w_a + w_b + 7:.1f}" y="{y + 14}" '
            f'font-family="ui-monospace,monospace" font-size="10" fill="#0f172a">'
            f"{_fmt_num(tot)} {unit} ({_fmt_num(a_val)}+{_fmt_num(b_val)})</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_paired_bar_chart(
    title: str,
    rows: list[tuple[str, float, float, str]],
    *,
    pair_labels: tuple[str, str] = ("1T", "Multi-Threaded"),
    unit: str = "ms",
    width: int = 720,
) -> str:
    """Render paired horizontal bars (e.g. 1T vs MT or Retained vs Peak MB)."""
    label_w = 152
    right_pad = 128
    bar_max = width - label_w - right_pad
    row_h = 34
    top = 52
    height = top + len(rows) * row_h + 14
    max_val = max((max(a, b) for _, a, b, _ in rows), default=1.0)
    max_val = max(max_val, 1e-9)

    aria = html.escape(f"{title} paired comparison chart ({unit})")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{aria}" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="max-width:100%;height:auto;display:block;margin:0.55rem auto;'
        'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="16" y="21" font-family="Inter,system-ui,sans-serif" font-size="12.5" '
        f'font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        '<rect x="16" y="30" width="12" height="9" rx="2" fill="#475569" opacity="0.34"/>'
        f'<text x="33" y="38" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        f'fill="#475569">{html.escape(pair_labels[0])}</text>'
        '<rect x="168" y="30" width="12" height="9" rx="2" fill="#475569" opacity="0.92"/>'
        f'<text x="185" y="38" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        f'fill="#475569">{html.escape(pair_labels[1])}</text>',
    ]
    for idx, (key, a_val, b_val, note) in enumerate(rows):
        m = _meta(key)
        y = top + idx * row_h
        w_a = max(2.0, (a_val / max_val) * bar_max)
        w_b = max(2.0, (b_val / max_val) * bar_max)
        fw = "700" if m["ours"] else "500"
        parts.append(
            f'<text x="{label_w - 10}" y="{y + 18}" text-anchor="end" '
            f'font-family="Inter,system-ui,sans-serif" font-size="10.5" font-weight="{fw}" '
            f'fill="#1e293b">{html.escape(m["label"])}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 3}" width="{w_a:.1f}" height="10" rx="2" '
            f'fill="{m["color"]}" opacity="0.32"/>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 15}" width="{w_b:.1f}" height="11" rx="2" '
            f'fill="{m["color"]}" opacity="0.92"/>'
        )
        x_txt = label_w + max(w_a, w_b) + 7.0
        parts.append(
            f'<text x="{x_txt:.1f}" y="{y + 12}" font-family="ui-monospace,monospace" '
            f'font-size="9.5" fill="#64748b">{_fmt_num(a_val)} {unit}</text>'
        )
        parts.append(
            f'<text x="{x_txt:.1f}" y="{y + 24}" font-family="ui-monospace,monospace" '
            f'font-size="9.8" font-weight="700" fill="#0f172a">'
            f"{_fmt_num(b_val)} {unit} {html.escape(note)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_pareto_chart(
    title: str,
    curves: list[tuple[str, list[tuple[float, float, str]]]],
    *,
    exact_ref_x: tuple[str, float] | None = None,
    x_label: str = "Query latency (ms, log scale)",
    y_label: str = "Recall@10",
    y_range: tuple[float, float] = (0.70, 1.01),
    width: int = 720,
    plot_height: int = 235,
) -> str:
    """Render Recall-vs-Latency Pareto frontier curves with log-X axis and exact line."""
    n_cols = min(max(len(curves), 1), 4)
    n_leg_rows = math.ceil(len(curves) / n_cols)
    leg_top = 42
    top = leg_top + n_leg_rows * 18 + 12
    left, right, bottom = 58, 30, 46
    height = top + plot_height + bottom
    plot_w = width - left - right

    xs = [x for _, pts in curves for x, _, _ in pts if x > 0]
    if exact_ref_x is not None and exact_ref_x[1] > 0:
        xs.append(exact_ref_x[1])
    x_min = min(xs, default=0.5) * 0.72
    x_max = max(xs, default=10.0) * 1.35
    log_lo = math.log10(x_min)
    log_hi = math.log10(x_max)
    x_ticks = _log_ticks(x_min, x_max)
    y_lo, y_hi = y_range

    def _x(v: float) -> float:
        frac = (math.log10(max(v, x_min)) - log_lo) / max(log_hi - log_lo, 1e-9)
        return left + plot_w * frac

    def _y(v: float) -> float:
        clamped = min(max(v, y_lo), y_hi)
        return top + plot_height * (1.0 - (clamped - y_lo) / max(y_hi - y_lo, 1e-9))

    aria = html.escape(f"{title} recall vs latency Pareto frontier")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{aria}" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="max-width:100%;height:auto;display:block;margin:0.55rem auto;'
        'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="16" y="21" font-family="Inter,system-ui,sans-serif" font-size="12.5" '
        f'font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        '<text x="16" y="34" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        'fill="#15803d">↖ Upper-left is better (higher recall, lower latency)</text>',
    ]

    col_w = (width - 32.0) / n_cols
    for idx, (key, _) in enumerate(curves):
        m = _meta(key)
        r_i, c_i = divmod(idx, n_cols)
        lx = 16.0 + c_i * col_w
        ly = leg_top + r_i * 18 + 7.0
        dash_attr = f' stroke-dasharray="{m["dash"]}"' if m["dash"] else ""
        parts.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 20:.1f}" y2="{ly:.1f}" '
            f'stroke="{m["color"]}" stroke-width="2.2"{dash_attr}/>'
        )
        parts.append(_marker_svg(m["marker"], lx + 10.0, ly, m["color"], r=3.1))
        fw = "700" if m["ours"] else "500"
        parts.append(
            f'<text x="{lx + 25:.1f}" y="{ly + 3.2:.1f}" font-family="Inter,system-ui,sans-serif" '
            f'font-size="10" font-weight="{fw}" fill="#1e293b">{html.escape(m["label"])}</text>'
        )

    # Shaded target zone (>= 0.95 recall)
    y_95 = _y(0.95)
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{max(y_95 - top, 0.0):.1f}" '
        'fill="#16a34a" fill-opacity="0.05"/>'
    )

    # Gridlines
    for y_tick in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        if y_tick < y_lo - 1e-6 or y_tick > y_hi + 1e-6:
            continue
        yy = _y(y_tick)
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 7}" y="{yy + 3.2:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#64748b">'
            f"{y_tick:.2f}</text>"
        )
    for xv in x_ticks:
        xx = _x(xv)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{top + plot_height}" '
            'stroke="#f8fafc" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{top + plot_height + 16}" text-anchor="middle" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#475569">'
            f"{_fmt_tick(xv)}</text>"
        )

    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_height}" x2="{width - right}" y2="{top + plot_height}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )

    if exact_ref_x is not None and exact_ref_x[1] > 0:
        rx = _x(exact_ref_x[1])
        parts.append(
            f'<line x1="{rx:.1f}" y1="{top}" x2="{rx:.1f}" y2="{top + plot_height}" '
            'stroke="#475569" stroke-width="1.4" stroke-dasharray="4 3"/>'
        )
        anchor = "end" if rx > left + plot_w * 0.72 else "start"
        dx = -5.0 if anchor == "end" else 5.0
        parts.append(
            f'<text x="{rx + dx:.1f}" y="{top + plot_height - 8}" text-anchor="{anchor}" '
            f'font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="600" '
            f'fill="#475569">{html.escape(exact_ref_x[0])} ({_fmt_num(exact_ref_x[1])} ms)</text>'
        )

    for key, pts in curves:
        m = _meta(key)
        sorted_pts = sorted(pts, key=lambda t: t[0])
        coords = [(_x(x), _y(y), lbl) for x, y, lbl in sorted_pts if x > 0]
        if not coords:
            continue
        p_str = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in coords)
        dash_attr = f' stroke-dasharray="{m["dash"]}"' if m["dash"] else ""
        parts.append(
            f'<polyline points="{p_str}" fill="none" stroke="{m["color"]}" '
            f'stroke-width="2.2"{dash_attr}/>'
        )
        for i, (px, py, lbl) in enumerate(coords):
            parts.append(_marker_svg(m["marker"], px, py, m["color"], r=3.7))
            if lbl and (i == 0 or i == len(coords) - 1 or i == len(coords) // 2):
                dy = -7.0 if py > top + 20 else 12.0
                parts.append(
                    f'<text x="{px:.1f}" y="{py + dy:.1f}" text-anchor="middle" '
                    f'font-family="ui-monospace,monospace" font-size="8.5" fill="{m["color"]}">'
                    f"{html.escape(lbl)}</text>"
                )

    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b">'
        f"{html.escape(x_label)}</text>"
    )
    parts.append(
        f'<text x="15" y="{top + plot_height / 2:.1f}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b" '
        f'transform="rotate(-90 15 {top + plot_height / 2:.1f})">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_tradeoff_scatter(
    title: str,
    points: list[tuple[str, float, float]],
    *,
    x_label: str = "Peak memory (MB, log scale; excludes input)",
    y_label: str = "Query latency (ms, log scale)",
    width: int = 720,
    plot_height: int = 235,
) -> str:
    """Render a 2D Memory-vs-Latency log-log scatter plot with non-colliding labels."""
    top, left, right, bottom = 46, 62, 34, 46
    height = top + plot_height + bottom
    plot_w = width - left - right

    xs = [x for _, x, _ in points if x > 0]
    ys = [y for _, _, y in points if y > 0]
    x_min, x_max = min(xs, default=0.5) * 0.65, max(xs, default=10.0) * 1.6
    y_min, y_max = min(ys, default=0.5) * 0.65, max(ys, default=10.0) * 1.6
    lx_lo, lx_hi = math.log10(x_min), math.log10(x_max)
    ly_lo, ly_hi = math.log10(y_min), math.log10(y_max)

    def _x(v: float) -> float:
        return left + plot_w * (math.log10(max(v, x_min)) - lx_lo) / max(lx_hi - lx_lo, 1e-9)

    def _y(v: float) -> float:
        return top + plot_height * (
            1.0 - (math.log10(max(v, y_min)) - ly_lo) / max(ly_hi - ly_lo, 1e-9)
        )

    aria = html.escape(f"{title} memory vs latency tradeoff scatter plot")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{aria}" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="max-width:100%;height:auto;display:block;margin:0.55rem auto;'
        'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="16" y="21" font-family="Inter,system-ui,sans-serif" font-size="12.5" '
        f'font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        '<text x="16" y="34" font-family="Inter,system-ui,sans-serif" font-size="9.5" '
        'fill="#15803d">↙ Lower-left is better (lower peak memory, lower latency)</text>',
    ]

    for tv in _log_ticks(y_min, y_max):
        yy = _y(tv)
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 7}" y="{yy + 3.2:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#64748b">'
            f"{_fmt_tick(tv)}</text>"
        )
    for xv in _log_ticks(x_min, x_max):
        xx = _x(xv)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{top + plot_height}" '
            'stroke="#f8fafc" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{top + plot_height + 16}" text-anchor="middle" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#475569">'
            f"{_fmt_tick(xv)}</text>"
        )

    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_height}" x2="{width - right}" y2="{top + plot_height}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )

    placed: list[tuple[float, float]] = []
    for key, xv, yv in points:
        if xv <= 0 or yv <= 0:
            continue
        m = _meta(key)
        px, py = _x(xv), _y(yv)
        parts.append(_marker_svg(m["marker"], px, py, m["color"], r=5.0 if m["ours"] else 4.2))
        # Offset label away from existing labels to prevent text collisions.
        cand_offsets = [(8.0, 3.0), (8.0, -9.0), (-8.0, 3.0), (8.0, 14.0), (-8.0, -9.0)]
        best_dx, best_dy = cand_offsets[0]
        for dx, dy in cand_offsets:
            tx, ty = px + dx, py + dy
            if tx > width - right - 58 and dx > 0:
                continue
            if ty < top + 10 or ty > top + plot_height - 4:
                continue
            if all(abs(tx - ox) > 48 or abs(ty - oy) > 12 for ox, oy in placed):
                best_dx, best_dy = dx, dy
                break
        tx, ty = px + best_dx, py + best_dy
        anchor = "start" if best_dx >= 0 else "end"
        placed.append((tx, ty))
        fw = "700" if m["ours"] else "500"
        parts.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" '
            f'font-family="Inter,system-ui,sans-serif" font-size="9.8" font-weight="{fw}" '
            f'fill="{m["color"]}">{html.escape(m["label"])}</text>'
        )

    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b">'
        f"{html.escape(x_label)}</text>"
    )
    parts.append(
        f'<text x="15" y="{top + plot_height / 2:.1f}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b" '
        f'transform="rotate(-90 15 {top + plot_height / 2:.1f})">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)
