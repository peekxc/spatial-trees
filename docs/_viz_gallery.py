"""Mosaic card gallery and benchmark chart helpers for `spatial_trees` documentation."""

from __future__ import annotations

import numpy as np

from spatial_trees import (
    CoverTree,
    GreedyTree,
    KdTree,
    NNDescent,
    QuadTree,
    SpatialBTree,
    SplitTree,
    Wspd,
    morton_encode,
    mst,
)

_CARD_FRAME = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
    'preserveAspectRatio="xMidYMid meet">'
    '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>'
)


def _card_open(clip_id: str | None = None) -> list[str]:
    if clip_id is None:
        return [_CARD_FRAME]
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">',
        f'<defs><clipPath id="{clip_id}"><rect x="7" y="7" width="166" height="106" rx="7"/>'
        "</clipPath></defs>",
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<g clip-path="url(#{clip_id})">',
    ]


def _card_close(parts: list[str], clipped: bool = False) -> str:
    if clipped:
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def _project_2d(
    pts: np.ndarray,
    *,
    pad_x: float = 16.0,
    pad_y: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    mins = np.min(pts, axis=0)
    maxs = np.max(pts, axis=0)
    span_x = float(maxs[0] - mins[0]) or 1.0
    span_y = float(maxs[1] - mins[1]) or 1.0
    us_w = 180.0 - 2.0 * pad_x
    us_h = 120.0 - 2.0 * pad_y
    scale = min(us_w / span_x, us_h / span_y)
    ox = pad_x + 0.5 * (us_w - span_x * scale)
    oy = pad_y + 0.5 * (us_h - span_y * scale)
    px = ox + (pts[:, 0] - float(mins[0])) * scale
    py = oy + (float(maxs[1]) - pts[:, 1]) * scale
    return px, py, float(mins[0]), float(maxs[1]), scale, ox, oy


def _svg_kdtree_tile(pts: np.ndarray) -> str:
    kd = KdTree(pts, leaf_size=4)
    st = kd.structure()
    px, py, x_min, y_max, scale, ox, oy = _project_2d(pts)
    parts = _card_open("mt-clip-kd")
    for nid in range(st.n_nodes):
        axis = int(st.split_dim[nid])
        if axis < 0:
            continue
        val = float(st.split_val[nid])
        lo = st.aabb_mins[nid]
        hi = st.aabb_maxs[nid]
        if axis == 0:
            sx = ox + (val - x_min) * scale
            y0 = oy + (y_max - float(hi[1])) * scale
            y1 = oy + (y_max - float(lo[1])) * scale
            parts.append(
                f'<line x1="{sx:.1f}" y1="{y0:.1f}" x2="{sx:.1f}" y2="{y1:.1f}" '
                'stroke="#dc2626" stroke-width="1.35" opacity="0.82"/>'
            )
        else:
            sy = oy + (y_max - val) * scale
            x0 = ox + (float(lo[0]) - x_min) * scale
            x1 = ox + (float(hi[0]) - x_min) * scale
            parts.append(
                f'<line x1="{x0:.1f}" y1="{sy:.1f}" x2="{x1:.1f}" y2="{sy:.1f}" '
                'stroke="#2563eb" stroke-width="1.35" opacity="0.82"/>'
            )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_covertree_tile(pts: np.ndarray) -> str:
    ct = CoverTree(pts, base=1.6)
    st = ct.structure()
    px, py, _x_min, _y_max, scale, _ox, _oy = _project_2d(pts, pad_x=22.0, pad_y=18.0)
    parts = _card_open("mt-clip-ct")
    palette = ("#dc2626", "#2563eb", "#0d9488")
    unique_lvls = sorted({int(v) for v in st.level if int(v) > -(1 << 20)}, reverse=True)
    shown_lvls = unique_lvls[:3]
    for nid in range(st.n_nodes):
        lvl = int(st.level[nid])
        if lvl not in shown_lvls:
            continue
        r = float(st.max_dist[nid]) * scale
        if r < 4.0:
            continue
        pid = int(st.point_ids[nid])
        col = palette[shown_lvls.index(lvl) % len(palette)]
        parts.append(
            f'<circle cx="{px[pid]:.1f}" cy="{py[pid]:.1f}" r="{r:.1f}" '
            f'fill="{col}" fill-opacity="0.06" stroke="{col}" stroke-width="1.2" '
            'stroke-dasharray="3 2" opacity="0.85"/>'
        )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_greedytree_tile(pts: np.ndarray) -> str:
    gt = GreedyTree(pts)
    perm = gt.permutation
    k = 7
    net = perm.order[:k]
    rad = float(perm.radii[k - 1])
    px, py, _x_min, _y_max, scale, _ox, _oy = _project_2d(pts, pad_x=20.0, pad_y=16.0)
    parts = _card_open("mt-clip-gt")
    net_set = set(int(i) for i in net)
    r_px = max(rad * scale * 0.5, 8.0)
    for pid in net:
        i = int(pid)
        parts.append(
            f'<circle cx="{px[i]:.1f}" cy="{py[i]:.1f}" r="{r_px:.1f}" '
            'fill="#dc2626" fill-opacity="0.08" stroke="#dc2626" stroke-width="1.2" '
            'stroke-dasharray="2.5 2"/>'
        )
    for i, (x, y) in enumerate(zip(px, py, strict=True)):
        if i in net_set:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.1" fill="#dc2626"/>')
        else:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.9" fill="#94a3b8"/>')
    return _card_close(parts, clipped=True)


def _svg_splittree_tile(pts: np.ndarray) -> str:
    sp = SplitTree(pts)
    st = sp.structure()
    px, py, x_min, y_max, scale, ox, oy = _project_2d(pts)
    parts = _card_open("mt-clip-sp")
    for nid in range(st.n_nodes):
        if int(st.depth[nid]) > 4:
            continue
        lo = st.aabb_mins[nid]
        hi = st.aabb_maxs[nid]
        bx = ox + (float(lo[0]) - x_min) * scale
        by = oy + (y_max - float(hi[1])) * scale
        bw = max((float(hi[0]) - float(lo[0])) * scale, 1.0)
        bh = max((float(hi[1]) - float(lo[1])) * scale, 1.0)
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            'fill="none" stroke="#64748b" stroke-width="0.9" opacity="0.45"/>'
        )
        axis = int(st.split_dim[nid])
        if axis == 0:
            sx = ox + (float(st.split_val[nid]) - x_min) * scale
            parts.append(
                f'<line x1="{sx:.1f}" y1="{by:.1f}" x2="{sx:.1f}" y2="{by + bh:.1f}" '
                'stroke="#dc2626" stroke-width="1.2" opacity="0.8"/>'
            )
        elif axis == 1:
            sy = oy + (y_max - float(st.split_val[nid])) * scale
            parts.append(
                f'<line x1="{bx:.1f}" y1="{sy:.1f}" x2="{bx + bw:.1f}" y2="{sy:.1f}" '
                'stroke="#2563eb" stroke-width="1.2" opacity="0.8"/>'
            )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_quadtree_tile(pts: np.ndarray) -> str:
    qt = QuadTree(pts, leaf_size=3)
    st = qt.structure()
    px, py, x_min, y_max, scale, ox, oy = _project_2d(pts)
    parts = _card_open("mt-clip-qt")
    for nid in range(st.n_nodes):
        cx = float(st.cell_centers[nid, 0])
        cy = float(st.cell_centers[nid, 1])
        half = 0.5 * float(st.cell_sides[nid])
        bx = ox + (cx - half - x_min) * scale
        by = oy + (y_max - (cy + half)) * scale
        side_px = max(float(st.cell_sides[nid]) * scale, 1.0)
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{side_px:.1f}" height="{side_px:.1f}" '
            'fill="#2563eb" fill-opacity="0.03" stroke="#2563eb" stroke-width="0.95" '
            'opacity="0.65"/>'
        )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_spatial_btree_tile(pts: np.ndarray) -> str:
    sbt = SpatialBTree(pts, bounds=(0.0, 0.0, 10.0, 10.0), order=8)
    hits = set(sbt.query_box([3.0, 3.0], [7.2, 7.2]).tolist())
    q = np.clip(np.round(pts / 10.0 * 65535.0), 0, 65535).astype(np.uint32)
    z_ord = np.argsort(morton_encode(q))

    def _px(x: float) -> float:
        return 16.0 + x * 14.8

    def _py(y: float) -> float:
        return 108.0 - y * 9.6

    poly = " ".join(f"{_px(pts[i, 0]):.1f},{_py(pts[i, 1]):.1f}" for i in z_ord)
    rx, ry = _px(3.0), _py(7.2)
    rw, rh = _px(7.2) - rx, _py(3.0) - ry
    parts = _card_open()
    parts.append(
        f'<polyline points="{poly}" fill="none" stroke="#2563eb" stroke-width="1.25" '
        'stroke-opacity="0.52"/>'
    )
    parts.append(
        f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
        'fill="#dc2626" fill-opacity="0.1" stroke="#dc2626" stroke-width="1.5" '
        'stroke-dasharray="3 2"/>'
    )
    for i in range(len(pts)):
        fill = "#dc2626" if i in hits else "#475569"
        r = "2.9" if i in hits else "2.0"
        parts.append(
            f'<circle cx="{_px(pts[i, 0]):.1f}" cy="{_py(pts[i, 1]):.1f}" r="{r}" fill="{fill}"/>'
        )
    return _card_close(parts)


def _svg_segment_tree_tile() -> str:
    """Clean schematic of elementary intervals over E and binary cover tree T(E)."""
    xs = [22.0, 56.0, 90.0, 124.0, 158.0]
    parts = _card_open()
    for x in xs:
        parts.append(
            f'<line x1="{x:.1f}" y1="16" x2="{x:.1f}" y2="54" '
            'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2.5 2"/>'
        )
    # Union support along axis
    parts.append('<line x1="16" y1="52" x2="164" y2="52" stroke="#94a3b8" stroke-width="1.2"/>')
    parts.append('<line x1="22" y1="52" x2="90" y2="52" stroke="#0d9488" stroke-width="3.6"/>')
    parts.append('<line x1="124" y1="52" x2="158" y2="52" stroke="#0d9488" stroke-width="3.6"/>')
    # Stacked intervals
    bars = [
        (22.0, 56.0, 22.0, "#dc2626"),
        (56.0, 90.0, 32.0, "#2563eb"),
        (124.0, 158.0, 42.0, "#7c3aed"),
    ]
    for a, b, y, col in bars:
        parts.append(
            f'<line x1="{a:.1f}" y1="{y:.1f}" x2="{b:.1f}" y2="{y:.1f}" '
            f'stroke="{col}" stroke-width="2.8" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{a:.1f}" cy="{y:.1f}" r="2.4" fill="{col}"/>')
        parts.append(f'<circle cx="{b:.1f}" cy="{y:.1f}" r="2.4" fill="{col}"/>')
    # Compact binary tree T(E) underneath
    edges = [
        (90, 66, 56, 82),
        (90, 66, 124, 82),
        (56, 82, 34, 100),
        (56, 82, 74, 100),
        (124, 82, 106, 100),
        (124, 82, 146, 100),
    ]
    for x0, y0, x1, y1 in edges:
        parts.append(
            f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#94a3b8" stroke-width="1.2"/>'
        )
    nodes = [
        (90, 66, "#94a3b8", False),
        (56, 82, "#dc2626", True),
        (124, 82, "#94a3b8", False),
        (34, 100, "#dc2626", True),
        (74, 100, "#2563eb", True),
        (106, 100, "#94a3b8", False),
        (146, 100, "#7c3aed", True),
    ]
    for cx, cy, col, hi in nodes:
        fill = col if hi else "#ffffff"
        parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="4.8" fill="{fill}" stroke="{col}" stroke-width="1.4"/>'
        )
    return _card_close(parts)


def _svg_interval_tree_tile() -> str:
    """Clean schematic of centered median splits and stabbed intervals."""
    parts = _card_open()
    splits = [(90.0, "#dc2626", 1.6), (48.0, "#2563eb", 1.2), (134.0, "#0d9488", 1.2)]
    for sx, col, sw in splits:
        parts.append(
            f'<line x1="{sx:.1f}" y1="16" x2="{sx:.1f}" y2="104" '
            f'stroke="{col}" stroke-width="{sw}" stroke-dasharray="3 2" opacity="0.8"/>'
        )
    segs = [
        (24.0, 112.0, 26.0, "#dc2626"),
        (64.0, 146.0, 40.0, "#dc2626"),
        (20.0, 74.0, 56.0, "#2563eb"),
        (36.0, 66.0, 70.0, "#2563eb"),
        (108.0, 158.0, 84.0, "#0d9488"),
        (120.0, 152.0, 96.0, "#0d9488"),
    ]
    for a, b, y, col in segs:
        parts.append(
            f'<line x1="{a:.1f}" y1="{y:.1f}" x2="{b:.1f}" y2="{y:.1f}" '
            f'stroke="{col}" stroke-width="3.0" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{a:.1f}" cy="{y:.1f}" r="2.4" fill="{col}"/>')
        parts.append(f'<circle cx="{b:.1f}" cy="{y:.1f}" r="2.4" fill="{col}"/>')
    return _card_close(parts)


def _svg_metrics_icon() -> str:
    """Schematic SVG showing L1, L2, and Linf unit balls alongside a geodesic arc."""
    parts = _card_open()
    parts.append(
        '<line x1="20" y1="60" x2="108" y2="60" stroke="#cbd5e1" stroke-width="1"/>'
        '<line x1="64" y1="16" x2="64" y2="104" stroke="#cbd5e1" stroke-width="1"/>'
        '<rect x="30" y="26" width="68" height="68" fill="none" stroke="#94a3b8" '
        'stroke-width="1.5" stroke-dasharray="3 2"/>'
        '<circle cx="64" cy="60" r="34" fill="#ef4444" fill-opacity="0.1" '
        'stroke="#dc2626" stroke-width="2"/>'
        '<polygon points="64,26 98,60 64,94 30,60" fill="#2563eb" fill-opacity="0.1" '
        'stroke="#2563eb" stroke-width="1.8"/>'
        '<circle cx="138" cy="60" r="24" fill="#f8fafc" stroke="#0d9488" stroke-width="1.8"/>'
        '<ellipse cx="138" cy="60" rx="24" ry="8" fill="none" stroke="#99f6e4" stroke-width="1.2"/>'
        '<path d="M123 48 Q138 38 154 64" fill="none" stroke="#dc2626" stroke-width="2"/>'
        '<circle cx="123" cy="48" r="2.8" fill="#dc2626"/>'
        '<circle cx="154" cy="64" r="2.8" fill="#dc2626"/>'
    )
    return _card_close(parts)


def _svg_knn_tile(pts: np.ndarray) -> str:
    """Clean single-panel k-NN query ball with highlighted nearest neighbors."""
    q = np.array([[5.0, 4.8]])
    kd = KdTree(pts)
    res = kd.query_knn(q, k=5)
    hits = set(int(i) for i in res.indices[0])
    rad = float(res.distances[0, -1])
    px, py, x_min, y_max, scale, ox, oy = _project_2d(pts, pad_x=16.0, pad_y=14.0)
    qx = ox + (float(q[0, 0]) - x_min) * scale
    qy = oy + (y_max - float(q[0, 1])) * scale
    r_px = rad * scale
    parts = _card_open("mt-clip-knn")
    parts.append(
        f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="{r_px:.1f}" '
        'fill="#dc2626" fill-opacity="0.09" stroke="#dc2626" stroke-width="1.5" '
        'stroke-dasharray="3 2"/>'
    )
    for i in hits:
        parts.append(
            f'<line x1="{qx:.1f}" y1="{qy:.1f}" x2="{px[i]:.1f}" y2="{py[i]:.1f}" '
            'stroke="#dc2626" stroke-width="1.3" opacity="0.75"/>'
        )
    for i, (x, y) in enumerate(zip(px, py, strict=True)):
        if i in hits:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.9" fill="#dc2626"/>')
        else:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.0" fill="#64748b"/>')
    parts.append(
        f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="3.6" fill="#f59e0b" '
        'stroke="#ffffff" stroke-width="1.2"/>'
    )
    return _card_close(parts, clipped=True)


def _svg_dual_tree_icon() -> str:
    """Schematic SVG showing paired Query (T_Q) and Reference (T_R) trees with pruning."""
    parts = _card_open()
    parts.append(
        '<line x1="46" y1="28" x2="28" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="46" y1="28" x2="64" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="28" y1="58" x2="20" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="28" y1="58" x2="38" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="64" y1="58" x2="54" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="64" y1="58" x2="72" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<circle cx="46" cy="28" r="5" fill="#dc2626"/>'
        '<circle cx="28" cy="58" r="4.5" fill="#dc2626"/>'
        '<circle cx="64" cy="58" r="4.5" fill="#dc2626"/>'
        '<circle cx="20" cy="88" r="3.5" fill="#fca5a5"/>'
        '<circle cx="38" cy="88" r="3.5" fill="#fca5a5"/>'
        '<circle cx="54" cy="88" r="3.5" fill="#fca5a5"/>'
        '<circle cx="72" cy="88" r="3.5" fill="#fca5a5"/>'
        '<line x1="134" y1="28" x2="116" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="134" y1="28" x2="152" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="116" y1="58" x2="108" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="116" y1="58" x2="126" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="152" y1="58" x2="142" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="152" y1="58" x2="160" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<circle cx="134" cy="28" r="5" fill="#2563eb"/>'
        '<circle cx="116" cy="58" r="4.5" fill="#2563eb"/>'
        '<circle cx="152" cy="58" r="4.5" fill="#2563eb"/>'
        '<circle cx="108" cy="88" r="3.5" fill="#93c5fd"/>'
        '<circle cx="126" cy="88" r="3.5" fill="#93c5fd"/>'
        '<circle cx="142" cy="88" r="3.5" fill="#93c5fd"/>'
        '<circle cx="160" cy="88" r="3.5" fill="#93c5fd"/>'
        '<path d="M68 58 Q90 42 112 58" fill="none" stroke="#16a34a" stroke-width="1.8" '
        'stroke-dasharray="3 2"/>'
        '<path d="M68 62 Q90 78 148 62" fill="none" stroke="#ea580c" stroke-width="1.6"/>'
    )
    return _card_close(parts)


def _svg_wspd_tile(pts: np.ndarray) -> str:
    wspd = Wspd(pts, s=2.5)
    sp = wspd.spanner()
    px, py, _x_min, _y_max, _scale, _ox, _oy = _project_2d(pts)
    parts = _card_open("mt-clip-wspd")
    for u, v in sp.edges:
        iu, iv = int(u), int(v)
        parts.append(
            f'<line x1="{px[iu]:.1f}" y1="{py[iu]:.1f}" x2="{px[iv]:.1f}" y2="{py[iv]:.1f}" '
            'stroke="#2563eb" stroke-width="0.95" opacity="0.45"/>'
        )
    # Highlight one separated cluster pair visually
    c1 = np.mean(np.column_stack([px[:12], py[:12]]), axis=0)
    c2 = np.mean(np.column_stack([px[12:24], py[12:24]]), axis=0)
    parts.append(
        f'<circle cx="{c1[0]:.1f}" cy="{c1[1]:.1f}" r="18" fill="#dc2626" fill-opacity="0.09" '
        'stroke="#dc2626" stroke-width="1.4" stroke-dasharray="3 2"/>'
    )
    parts.append(
        f'<circle cx="{c2[0]:.1f}" cy="{c2[1]:.1f}" r="18" fill="#0d9488" fill-opacity="0.09" '
        'stroke="#0d9488" stroke-width="1.4" stroke-dasharray="3 2"/>'
    )
    parts.append(
        f'<line x1="{c1[0]:.1f}" y1="{c1[1]:.1f}" x2="{c2[0]:.1f}" y2="{c2[1]:.1f}" '
        'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="2.5 2"/>'
    )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_mst_tile(pts: np.ndarray) -> str:
    res = mst(pts)
    px, py, _x_min, _y_max, _scale, _ox, _oy = _project_2d(pts)
    cutoff = float(np.quantile(res.weights, 0.92)) if res.weights.size > 0 else 0.0
    parts = _card_open("mt-clip-mst")
    for (u, v), w in zip(res.edges, res.weights, strict=True):
        iu, iv = int(u), int(v)
        is_bridge = float(w) >= cutoff
        col = "#dc2626" if is_bridge else "#2563eb"
        sw = "2.0" if is_bridge else "1.35"
        parts.append(
            f'<line x1="{px[iu]:.1f}" y1="{py[iu]:.1f}" x2="{px[iv]:.1f}" y2="{py[iv]:.1f}" '
            f'stroke="{col}" stroke-width="{sw}" opacity="0.88"/>'
        )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_nn_descent_tile(pts: np.ndarray) -> str:
    idx = NNDescent(pts, n_neighbors=6, seed=7)
    g = idx.neighbor_graph()
    sg = idx.search_graph()
    px, py, _x_min, _y_max, _scale, _ox, _oy = _project_2d(pts)
    parts = _card_open("mt-clip-nnd")
    for u in range(pts.shape[0]):
        for j in range(min(3, g.indices.shape[1])):
            v = int(g.indices[u, j])
            parts.append(
                f'<line x1="{px[u]:.1f}" y1="{py[u]:.1f}" x2="{px[v]:.1f}" y2="{py[v]:.1f}" '
                'stroke="#2563eb" stroke-width="0.9" opacity="0.32"/>'
            )
    for u in range(pts.shape[0]):
        s_i = int(sg.indptr[u])
        e_i = min(int(sg.indptr[u + 1]), s_i + 2)
        for p_idx in range(s_i, e_i):
            v = int(sg.indices[p_idx])
            parts.append(
                f'<line x1="{px[u]:.1f}" y1="{py[u]:.1f}" x2="{px[v]:.1f}" y2="{py[v]:.1f}" '
                'stroke="#dc2626" stroke-width="1.15" opacity="0.55"/>'
            )
    for x, y in zip(px, py, strict=True):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="#1e293b"/>')
    return _card_close(parts, clipped=True)


def _svg_kernel_sums_icon() -> str:
    """Schematic SVG illustrating Barnes-Hut far-field cell approximation."""
    parts = _card_open()
    parts.append(
        '<rect x="104" y="24" width="52" height="52" rx="3" fill="#eff6ff" '
        'stroke="#2563eb" stroke-width="1.6"/>'
        '<circle cx="118" cy="38" r="2.6" fill="#64748b"/>'
        '<circle cx="138" cy="34" r="2.6" fill="#64748b"/>'
        '<circle cx="144" cy="58" r="2.6" fill="#64748b"/>'
        '<circle cx="122" cy="62" r="2.6" fill="#64748b"/>'
        '<circle cx="130" cy="48" r="4.5" fill="#2563eb"/>'
        '<line x1="36" y1="82" x2="130" y2="48" stroke="#dc2626" stroke-width="1.8" '
        'stroke-dasharray="4 3"/>'
        '<circle cx="36" cy="82" r="4.5" fill="#dc2626"/>'
        '<text x="72" y="55" font-family="ui-monospace,monospace" font-size="10" '
        'fill="#dc2626">s / r &lt; θ</text>'
    )
    return _card_close(parts)


def _svg_playground_icon() -> str:
    """Schematic SVG representing the interactive browser WebAssembly playground."""
    parts = _card_open()
    parts.append(
        '<rect x="14" y="14" width="152" height="14" rx="3" fill="#f1f5f9"/>'
        '<circle cx="24" cy="21" r="3" fill="#dc2626"/>'
        '<circle cx="34" cy="21" r="3" fill="#f59e0b"/>'
        '<circle cx="44" cy="21" r="3" fill="#16a34a"/>'
        '<circle cx="72" cy="68" r="24" fill="#ef4444" fill-opacity="0.12" '
        'stroke="#dc2626" stroke-width="1.6" stroke-dasharray="3 2"/>'
        '<line x1="72" y1="68" x2="58" y2="54" stroke="#dc2626" stroke-width="1.4"/>'
        '<line x1="72" y1="68" x2="88" y2="60" stroke="#dc2626" stroke-width="1.4"/>'
        '<line x1="72" y1="68" x2="78" y2="86" stroke="#dc2626" stroke-width="1.4"/>'
        '<circle cx="58" cy="54" r="3.2" fill="#dc2626"/>'
        '<circle cx="88" cy="60" r="3.2" fill="#dc2626"/>'
        '<circle cx="78" cy="86" r="3.2" fill="#dc2626"/>'
        '<circle cx="72" cy="68" r="3.8" fill="#f59e0b" stroke="#ffffff" stroke-width="1"/>'
        '<circle cx="36" cy="48" r="2.6" fill="#64748b"/>'
        '<circle cx="42" cy="90" r="2.6" fill="#64748b"/>'
        '<rect x="116" y="36" width="44" height="6" rx="3" fill="#e2e8f0"/>'
        '<rect x="116" y="36" width="28" height="6" rx="3" fill="#dc2626"/>'
        '<rect x="116" y="52" width="44" height="6" rx="3" fill="#e2e8f0"/>'
        '<rect x="116" y="52" width="34" height="6" rx="3" fill="#0d9488"/>'
        '<rect x="116" y="68" width="44" height="6" rx="3" fill="#e2e8f0"/>'
        '<rect x="116" y="68" width="20" height="6" rx="3" fill="#2563eb"/>'
        '<text x="138" y="96" text-anchor="middle" font-family="ui-monospace,monospace" '
        'font-size="9.5" font-weight="700" fill="#654ff0">WASM</text>'
    )
    return _card_close(parts)


def _render_mosaic(
    cards: list[tuple[str, str, str, str]],
    *,
    grid_class: str,
) -> str:
    """Render a responsive mosaic of clickable cards with unified SVG thumbnails."""
    parts = [f'<div class="{grid_class}">']
    for title, subtitle, href, svg in cards:
        parts.append(
            f'<a class="mt-mosaic-card" href="{href}" '
            f'title="{title} — {subtitle}" aria-label="{title}">'
            f'<div class="mt-mosaic-thumb">{svg}</div>'
            f'<div class="mt-mosaic-meta">'
            f'<span class="mt-mosaic-title">{title}</span>'
            f'<span class="mt-mosaic-tag">{subtitle}</span>'
            f"</div></a>"
        )
    parts.append("</div>")
    return "".join(parts)


def gallery_trees_mosaic() -> str:
    """Render the 8-tile Trees mosaic linking to each tree guide."""
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.6, 9.4, size=(30, 2))
    clusters = np.vstack(
        [
            rng.normal([2.6, 3.0], 0.85, size=(12, 2)),
            rng.normal([7.4, 7.0], 0.85, size=(12, 2)),
        ]
    )
    cards = [
        ("k-d Trees", "Lp · axis splits", "trees/kdtree/", _svg_kdtree_tile(pts)),
        ("Cover Trees", "metric · dynamic", "trees/covertree/", _svg_covertree_tile(clusters)),
        ("Greedy Trees", "r-nets · (1+ε)-NN", "trees/greedy_tree/", _svg_greedytree_tile(pts)),
        ("Split Trees", "O(dn log n) · WSPD", "trees/split_tree/", _svg_splittree_tile(pts[:24])),
        ("Quadtrees", "2D · kernel sums", "trees/quadtree/", _svg_quadtree_tile(pts)),
        (
            "Spatial B-Trees",
            "Z-order · dynamic",
            "trees/btree/",
            _svg_spatial_btree_tile(pts[:24]),
        ),
        ("Segment Trees", "intervals · lazy", "trees/segment_tree/", _svg_segment_tree_tile()),
        ("Interval Trees", "stabbing · O(m)", "trees/interval_tree/", _svg_interval_tree_tile()),
    ]
    return _render_mosaic(cards, grid_class="mt-mosaic-grid mt-mosaic-4")


def gallery_algorithms_mosaic() -> str:
    """Render the 8-tile Algorithms mosaic with NN-Descent last among algorithms."""
    rng = np.random.default_rng(11)
    pts = np.vstack(
        [
            rng.normal([2.2, 2.6], 0.7, size=(12, 2)),
            rng.normal([7.2, 6.6], 0.8, size=(12, 2)),
            rng.normal([6.6, 2.2], 0.65, size=(10, 2)),
        ]
    )
    cards = [
        ("Metrics", "Lp · geodesic · stat", "algorithms/metrics/", _svg_metrics_icon()),
        (
            "Nearest Neighbors",
            "k-NN · radius · box",
            "algorithms/nearest_neighbors/",
            _svg_knn_tile(pts),
        ),
        ("Dual-Tree", "Q × R pruning", "algorithms/dual_tree/", _svg_dual_tree_icon()),
        ("WSPD", "spanners · closest pair", "algorithms/wspd/", _svg_wspd_tile(pts)),
        ("MST", "Dual-Tree Borůvka", "algorithms/mst/", _svg_mst_tile(pts)),
        (
            "Kernel Sums",
            "Barnes-Hut · order 0/2",
            "algorithms/kernel_sums/",
            _svg_kernel_sums_icon(),
        ),
        (
            "NN-Descent",
            "high-D approx k-NN",
            "algorithms/nn_descent/",
            _svg_nn_descent_tile(pts),
        ),
        ("Playground", "live Rust WASM", "playground/", _svg_playground_icon()),
    ]
    return _render_mosaic(cards, grid_class="mt-mosaic-grid mt-mosaic-4")


def render_bar_chart(
    title: str,
    rows: list[tuple[str, float, str]],
    *,
    unit: str = "ms",
    width: int = 620,
) -> str:
    """Render a clean horizontal bar chart SVG for benchmark comparisons."""
    label_w = 215
    right_pad = 78
    bar_max = width - label_w - right_pad
    row_h = 28
    top = 34
    height = top + len(rows) * row_h + 14
    max_val = max(v for _, v, _ in rows) if rows else 1.0
    max_val = max(max_val, 1e-9)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="max-width:100%;height:auto;display:block;'
        f'margin:0.6rem auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="14" y="21" font-family="Inter,system-ui,sans-serif" font-size="12" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
    ]
    for idx, (label, val, color) in enumerate(rows):
        y = top + idx * row_h
        bw = max(3.0, (val / max_val) * bar_max)
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 14}" text-anchor="end" '
            f'font-family="Inter,system-ui,sans-serif" font-size="11" fill="#334155">'
            f"{label}</text>"
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 3}" width="{bw:.1f}" height="15" rx="3" '
            f'fill="{color}" opacity="0.88"/>'
        )
        parts.append(
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 14}" '
            f'font-family="ui-monospace,monospace" font-size="11" fill="#0f172a">'
            f"{val:.2f} {unit}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_line_chart(
    title: str,
    x_labels: list[str],
    series: list[tuple[str, list[float], str]],
    *,
    x_title: str = "",
    y_unit: str = "ms",
    width: int = 640,
    height: int = 270,
) -> str:
    """Render a clean multi-series SVG line chart for dimension and size sweeps."""
    left, right, top, bottom = 58, 22, 46, 44
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_y = max((v for _, ys, _ in series for v in ys if v == v), default=1.0)
    max_y = max(max_y * 1.1, 1e-6)
    n_x = max(len(x_labels), 1)

    def _x(i: int) -> float:
        return left + (plot_w * i / max(n_x - 1, 1))

    def _y(v: float) -> float:
        return top + plot_h * (1.0 - v / max_y)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="max-width:100%;height:auto;display:block;'
        f'margin:0.6rem auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="14" y="20" font-family="Inter,system-ui,sans-serif" font-size="12" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
    ]
    # Legend row under title
    lx = 14.0
    for name, _, color in series:
        parts.append(
            f'<line x1="{lx:.1f}" y1="34" x2="{lx + 14:.1f}" y2="34" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        parts.append(
            f'<text x="{lx + 18:.1f}" y="37" font-family="Inter,system-ui,sans-serif" '
            f'font-size="10" fill="#334155">{name}</text>'
        )
        lx += 26.0 + len(name) * 6.0

    # Horizontal gridlines & y ticks
    for tick in range(5):
        val = max_y * tick / 4.0
        yy = _y(val)
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 6}" y="{yy + 3:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#64748b">'
            f"{val:.0f}</text>"
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    for i, lbl in enumerate(x_labels):
        xx = _x(i)
        parts.append(
            f'<text x="{xx:.1f}" y="{top + plot_h + 15}" text-anchor="middle" '
            f'font-family="ui-monospace,monospace" font-size="10" fill="#475569">{lbl}</text>'
        )
    if x_title:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" '
            f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b">'
            f"{x_title}</text>"
        )
    parts.append(
        f'<text x="14" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b" '
        f'transform="rotate(-90 14 {top + plot_h / 2:.1f})">{y_unit}</text>'
    )
    for _, ys, color in series:
        pts_str = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(ys) if v == v)
        parts.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{color}" stroke-width="2.2"/>'
        )
        for i, v in enumerate(ys):
            if v == v:
                parts.append(f'<circle cx="{_x(i):.1f}" cy="{_y(v):.1f}" r="3.2" fill="{color}"/>')
    parts.append("</svg>")
    return "".join(parts)
