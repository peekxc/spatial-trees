"""Contains accessible SVG and HTML renderers for inspecting spatial and metric trees."""

from __future__ import annotations

import html
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..btree import BTree
from ..cluster import ClusterHierarchy, ClusterResult, CondensedTree, DensityClusterTree
from ..covertree import CoverTree
from ..greedy_tree import GreedyTree
from ..kdtree import KdTree
from ..nn_descent import NNDescent
from ..quadtree import QuadTree
from ..segment_tree import IntervalTree, SegmentTree
from ..split_tree import SplitTree
from ..types import (
    BTreeStructure,
    CoverTreeStructure,
    GreedyTreeStructure,
    IntervalTreeStructure,
    KdTreeStructure,
    MstResult,
    Points,
    QuadTreeStructure,
    RadiusGraph,
    SegmentTreeStructure,
    SplitTreeStructure,
)
from ..utility import ensure
from ..wspd import Wspd

type Displayable = (
    KdTree
    | CoverTree
    | GreedyTree
    | SplitTree
    | QuadTree
    | SegmentTree
    | IntervalTree
    | BTree
    | Wspd
    | MstResult
    | ClusterHierarchy
    | CondensedTree
    | ClusterResult
    | DensityClusterTree
    | NNDescent
    | RadiusGraph
)
type _Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class _SvgOpts:
    width: int
    height: int
    max_nodes: int
    max_points: int


@dataclass(frozen=True)
class _Transform2D:
    lo_x: float
    lo_y: float
    ox: float
    oy: float
    sx: float
    sy: float

    @classmethod
    def from_bounds(
        cls,
        rect: _Rect,
        lo_x: float,
        hi_x: float,
        lo_y: float,
        hi_y: float,
        *,
        pad: float = 16.0,
        isotropic: bool = False,
    ) -> _Transform2D:
        x0, y0, w, h = rect
        span_x = hi_x - lo_x if hi_x > lo_x else 1.0
        span_y = hi_y - lo_y if hi_y > lo_y else 1.0
        us_w, us_h = max(w - 2.0 * pad, 1.0), max(h - 2.0 * pad, 1.0)
        if isotropic:
            s = min(us_w / span_x, us_h / span_y)
            return cls(
                lo_x,
                lo_y,
                x0 + 0.5 * (w - span_x * s),
                y0 + 0.5 * (h + span_y * s),
                s,
                s,
            )
        return cls(lo_x, lo_y, x0 + pad, y0 + h - pad, us_w / span_x, us_h / span_y)

    @classmethod
    def from_points(
        cls,
        rect: _Rect,
        pts: Points,
        *,
        pad: float = 16.0,
        isotropic: bool = False,
    ) -> _Transform2D:
        lo_x, lo_y = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        hi_x, hi_y = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
        return cls.from_bounds(rect, lo_x, hi_x, lo_y, hi_y, pad=pad, isotropic=isotropic)

    def xy(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + (x - self.lo_x) * self.sx, self.oy - (y - self.lo_y) * self.sy

    def at(self, pts: Points, idx: Any) -> tuple[float, float]:
        return self.xy(float(pts[idx, 0]), float(pts[idx, 1]))

    def scatter(
        self,
        parts: list[str],
        pts: Points,
        max_points: int,
        *,
        r: float | None = None,
    ) -> None:
        n = pts.shape[0]
        step = max(1, n // max_points) if n > max_points else 1
        pt_r = (2.6 if n <= 200 else 1.8) if r is None else r
        for row in pts[::step]:
            cx, cy = self.xy(float(row[0]), float(row[1]))
            parts.append(f'<circle class="mt-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="{pt_r:.1f}"/>')


_AXIS_PALETTE: tuple[str, ...] = (
    "#d63031",
    "#0984e3",
    "#00b894",
    "#6c5ce7",
    "#e17055",
    "#00cec9",
)


def _axis_color(axis: int) -> str:
    return _AXIS_PALETTE[axis % len(_AXIS_PALETTE)]


def _svg_open(width: int, height: int, aria_label: str) -> list[str]:
    safe_label = html.escape(aria_label, quote=True)
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_label}" '
        'style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">',
        "<style>"
        ".mt-bg{fill:var(--mt-bg,#ffffff);stroke:var(--mt-border,#d8dee9);stroke-width:1}"
        ".mt-panel{fill:var(--mt-panel,#f8fafc);stroke:var(--mt-border,#d8dee9);stroke-width:1}"
        ".mt-title{font-size:12px;font-weight:600;fill:var(--mt-fg,#1e293b)}"
        ".mt-sub{font-size:10px;fill:var(--mt-muted,#64748b)}"
        ".mt-edge{stroke:var(--mt-edge,#94a3b8);stroke-width:1.25;fill:none}"
        ".mt-pt{fill:var(--mt-pt,#0f172a);opacity:0.8}"
        ".mt-leaf{fill:var(--mt-leaf,#f1f5f9);stroke:var(--mt-fg,#334155);stroke-width:1.2}"
        ".mt-lbl{font-size:9px;fill:var(--mt-fg,#1e293b);text-anchor:middle}"
        ".mt-nlbl{font-size:8.5px;fill:#ffffff;font-weight:600;text-anchor:middle}"
        "</style>",
        f'<rect class="mt-bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8"/>',
    ]


def _close_svg(parts: list[str]) -> str:
    parts.append("</svg>")
    return "\n".join(parts)


def _render_empty_svg(title: str, subtitle: str, width: int) -> str:
    parts = _svg_open(width, 84, f"{title}: {subtitle}")
    parts.append(f'<text class="mt-title" x="18" y="34">{html.escape(title)}</text>')
    parts.append(f'<text class="mt-sub" x="18" y="56">{html.escape(subtitle)}</text>')
    return _close_svg(parts)


def _open_card(
    opts: _SvgOpts,
    header: str,
    sub: str,
    *,
    top_y: float = 52.0,
    bot_pad: float = 14.0,
) -> tuple[list[str], _Rect]:
    parts = _svg_open(opts.width, opts.height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    return parts, (16.0, top_y, opts.width - 32.0, max(opts.height - top_y - bot_pad, 60.0))


def _split_rect(rect: _Rect, ratio: float = 0.5, gap: float = 12.0) -> tuple[_Rect, _Rect]:
    x0, y0, w, h = rect
    left_w = (w - gap) * ratio
    return (x0, y0, left_w, h), (x0 + left_w + gap, y0, (w - gap) - left_w, h)


def _panel_bg(
    parts: list[str],
    rect: _Rect,
    *,
    title: str | None = None,
    clip_id: str | None = None,
) -> None:
    x0, y0, w, h = rect
    if clip_id is not None:
        parts.append(
            f'<defs><clipPath id="{clip_id}">'
            f'<rect x="{x0 + 1.0:.1f}" y="{y0 + 1.0:.1f}" '
            f'width="{w - 2.0:.1f}" height="{h - 2.0:.1f}" rx="5"/>'
            "</clipPath></defs>"
        )
    _rect(parts, x0, y0, w, h, 'class="mt-panel" rx="6"')
    if title is not None:
        _text(parts, x0 + 12, y0 + 18, title, "mt-sub")


def _svg_edge(parts: list[str], p1: tuple[float, float], p2: tuple[float, float]) -> None:
    parts.append(
        f'<line class="mt-edge" x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" '
        f'x2="{p2[0]:.1f}" y2="{p2[1]:.1f}"/>'
    )


def _line(parts: list[str], x1: float, y1: float, x2: float, y2: float, style: str) -> None:
    parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {style}/>')


def _circle(parts: list[str], cx: float, cy: float, r: float, style: str) -> None:
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" {style}/>')


def _rect(parts: list[str], x: float, y: float, w: float, h: float, style: str) -> None:
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" {style}/>')


def _text(parts: list[str], x: float, y: float, label: object, cls: str, attrs: str = "") -> None:
    parts.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}"{attrs}>{label}</text>')


def _draw_tree_edges(
    parts: list[str],
    coords: dict[int, tuple[float, float]],
    nodes: Iterable[int],
    parent_of: Callable[[int], int],
) -> None:
    """Draw parent-to-child edges for every node in `nodes` whose parent is also placed."""
    for nid in nodes:
        par = parent_of(nid)
        if par in coords and nid in coords:
            _svg_edge(parts, coords[par], coords[nid])


def _draw_point_edges(
    parts: list[str],
    xf: _Transform2D,
    pts: Points,
    edges: np.ndarray,
    style: str,
) -> None:
    for u, v in edges:
        _line(parts, *xf.at(pts, u), *xf.at(pts, v), style)


def _edges_within(edges: np.ndarray, n: int) -> np.ndarray:
    """Keep the rows of an ``(e, 2)`` edge array whose endpoints both lie in ``0..n``."""
    return edges[np.all((edges >= 0) & (edges < n), axis=1)]


def _csr_edges(indptr: np.ndarray, indices: np.ndarray, per_row: int | None = None) -> np.ndarray:
    """Return CSR ``(row, index)`` pairs in storage order, keeping at most ``per_row`` per row."""
    rows = np.repeat(np.arange(indptr.size - 1), np.diff(indptr))
    edges = np.column_stack((rows, indices))
    return edges if per_row is None else edges[np.arange(rows.size) - indptr[rows] < per_row]


def _layout_by_depth(
    depths: Sequence[int],
    rect: _Rect,
    pad_x: float = 20.0,
    pad_y: float = 24.0,
) -> dict[int, tuple[float, float]]:
    x0, y0, w, h = rect
    by_depth: dict[int, list[int]] = {}
    for nid, d in enumerate(depths):
        by_depth.setdefault(d, []).append(nid)
    max_d = max(by_depth.keys(), default=0)
    span_x, span_y = max(w - 2.0 * pad_x, 10.0), max(h - 2.0 * pad_y, 10.0)
    coords: dict[int, tuple[float, float]] = {}
    for d, nids in by_depth.items():
        cy = y0 + pad_y + (0.0 if max_d == 0 else (d / max_d) * span_y)
        for pos, nid in enumerate(nids):
            coords[nid] = (x0 + pad_x + ((pos + 0.5) / len(nids)) * span_x, cy)
    return coords


def _bfs_nodes(
    children: Callable[[int], Iterable[int]],
    max_nodes: int,
) -> tuple[list[int], dict[int, int]]:
    """Select up to `max_nodes` nodes in breadth-first order from root 0, with their depths."""
    queue = [(0, 0)]
    visible: list[int] = []
    depths: dict[int, int] = {}
    head = 0
    while head < len(queue) and len(visible) < max_nodes:
        nid, d = queue[head]
        head += 1
        visible.append(nid)
        depths[nid] = d
        queue.extend((cid, d + 1) for cid in children(nid))
    return visible, depths


def _select_visible_nodes(struct: KdTreeStructure, max_nodes: int) -> list[int]:
    """Select up to `max_nodes` nodes in breadth-first order starting from root 0."""

    def _children(nid: int) -> list[int]:
        return [c for c in (int(struct.left[nid]), int(struct.right[nid])) if c >= 0]

    return _bfs_nodes(_children, max_nodes)[0]


def _compute_tree_layout(
    struct: KdTreeStructure,
    visible: Sequence[int],
    rect: _Rect,
) -> dict[int, tuple[float, float]]:
    """Assign 2D coordinates to visible binary-tree nodes using in-order x placement."""
    x0, y0, w, h = rect
    vis_set = set(visible)
    order: list[int] = []

    def _inorder(nid: int) -> None:
        left, right = int(struct.left[nid]), int(struct.right[nid])
        if left in vis_set:
            _inorder(left)
        order.append(nid)
        if right in vis_set:
            _inorder(right)

    _inorder(0)
    max_d = max((int(struct.depth[n]) for n in visible), default=0)
    pad_x, pad_y = 18.0, 22.0
    span_x, span_y = max(w - 2.0 * pad_x, 1.0), max(h - 2.0 * pad_y, 1.0)
    n_ord = max(len(order) - 1, 1)
    return {
        nid: (
            x0 + pad_x + (0.5 if len(order) == 1 else rank / n_ord) * span_x,
            y0 + pad_y + (0.0 if max_d == 0 else int(struct.depth[nid]) / max_d) * span_y,
        )
        for rank, nid in enumerate(order)
    }


def _draw_hierarchy_node(
    parts: list[str],
    struct: KdTreeStructure,
    nid: int,
    cx: float,
    cy: float,
    radius: float,
) -> None:
    if int(struct.left[nid]) < 0:
        _circle(parts, cx, cy, radius, 'class="mt-leaf"')
        if radius >= 9.0:
            _text(parts, cx, cy + 3.0, int(struct.counts[nid]), "mt-lbl")
        return
    sdim = int(struct.split_dim[nid])
    _circle(parts, cx, cy, radius, f'fill="{_axis_color(sdim)}" stroke="#ffffff" stroke-width="1"')
    if radius >= 9.0:
        _text(parts, cx, cy + 3.0, f"x{sdim}", "mt-nlbl")


def _draw_hierarchy_panel(
    parts: list[str],
    struct: KdTreeStructure,
    rect: _Rect,
    max_nodes: int,
) -> None:
    _panel_bg(parts, rect)
    visible = _select_visible_nodes(struct, max_nodes)
    coords = _compute_tree_layout(struct, visible, rect)
    _draw_tree_edges(parts, coords, visible, lambda n: int(struct.parent[n]))
    radius = 10.0 if len(visible) <= 31 else 7.0
    for nid in visible:
        _draw_hierarchy_node(parts, struct, nid, *coords[nid], radius)


def _split_child_cells(
    cell: tuple[float, float, float, float],
    sdim: int,
    sval: float,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    cx0, cx1, cy0, cy1 = cell
    if sdim == 0:
        return (cx0, sval, cy0, cy1), (sval, cx1, cy0, cy1)
    return (cx0, cx1, cy0, sval), (cx0, cx1, sval, cy1)


def _append_kd_split_line(
    parts: list[str],
    cell: tuple[float, float, float, float],
    sdim: int,
    sval: float,
    depth: int,
    xf: _Transform2D,
) -> None:
    cx0, cx1, cy0, cy1 = cell
    style = f'stroke="{_axis_color(sdim)}" stroke-width="1.4" '
    style += f'stroke-opacity="{max(0.32, 0.88 - 0.09 * depth):.2f}"'
    gap_px = 2.0
    if sdim == 0:
        x_c, y_hi = xf.xy(sval, cy1)
        _, y_lo = xf.xy(sval, cy0)
        y_hi, y_lo = y_hi + gap_px, y_lo - gap_px
        if y_lo > y_hi:
            _line(parts, x_c, y_lo, x_c, y_hi, style)
        return
    x_lo, y_c = xf.xy(cx0, sval)
    x_hi, _ = xf.xy(cx1, sval)
    x_lo, x_hi = x_lo + gap_px, x_hi - gap_px
    if x_hi > x_lo:
        _line(parts, x_lo, y_c, x_hi, y_c, style)


def _draw_spatial_2d_panel(
    parts: list[str],
    struct: KdTreeStructure,
    rect: _Rect,
    opts: _SvgOpts,
) -> None:
    _panel_bg(parts, rect)
    root_box = (
        float(struct.aabb_mins[0, 0]),
        float(struct.aabb_maxs[0, 0]),
        float(struct.aabb_mins[0, 1]),
        float(struct.aabb_maxs[0, 1]),
    )
    xf = _Transform2D.from_bounds(rect, *root_box)
    cells: dict[int, tuple[float, float, float, float]] = {0: root_box}
    for nid in _select_visible_nodes(struct, opts.max_nodes):
        sdim = int(struct.split_dim[nid])
        if sdim < 0 or nid not in cells:
            continue
        sval = float(struct.split_val[nid])
        _append_kd_split_line(parts, cells[nid], sdim, sval, int(struct.depth[nid]), xf)
        left_cell, right_cell = _split_child_cells(cells[nid], sdim, sval)
        pairs = ((int(struct.left[nid]), left_cell), (int(struct.right[nid]), right_cell))
        for cid, child_cell in pairs:
            if cid >= 0:
                cells[cid] = child_cell
    xf.scatter(parts, struct.points, opts.max_points)


def _render_kdtree_svg(tree: KdTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = f"KdTree ({tree.metric}, {tree.split_rule})"
    sub = (
        f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}, "
        f"height={struct.height}, leaf_size={tree.leaf_size}"
    )
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    if struct.dim == 2:
        left, right = _split_rect(body)
        _draw_spatial_2d_panel(parts, struct, left, opts)
        _draw_hierarchy_panel(parts, struct, right, opts.max_nodes)
    else:
        _draw_hierarchy_panel(parts, struct, body, opts.max_nodes)
    return _close_svg(parts)


def _draw_histogram_panel(
    parts: list[str],
    values: np.ndarray,
    label: str,
    rect: _Rect,
) -> None:
    _panel_bg(parts, rect, title=label)
    if values.size == 0:
        return
    counts, edges = np.histogram(values, bins=min(14, max(4, int(np.sqrt(values.size)))))
    max_c = int(np.max(counts))
    if max_c == 0:
        return
    x0, y0, w, h = rect
    pad_x = 14.0
    bot_y = y0 + h - 22.0
    bar_area_h = max(bot_y - (y0 + 28.0), 10.0)
    bar_w = max(w - 2.0 * pad_x, 10.0) / len(counts)
    for i, c in enumerate(counts):
        bh = (int(c) / max_c) * bar_area_h
        x = x0 + pad_x + i * bar_w + 1.0
        bar_style = 'fill="#0984e3" fill-opacity="0.78" rx="1.5"'
        _rect(parts, x, bot_y - bh, max(bar_w - 2.0, 1.0), bh, bar_style)
    _text(parts, x0 + pad_x, y0 + h - 7, f"{float(edges[0]):.2g}", "mt-sub")
    end_lbl = f"{float(edges[-1]):.2g}"
    _text(parts, x0 + w - pad_x, y0 + h - 7, end_lbl, "mt-sub", ' text-anchor="end"')


def _balanced_tree_x(
    children: Callable[[int], Sequence[int]],
    visible: Sequence[int],
) -> dict[int, float]:
    """Assign normalized x in [0, 1] by centering each parent over its children."""
    vis_set = set(visible)
    x_pos: dict[int, float] = {}
    counter = 0

    def _assign(nid: int) -> float:
        nonlocal counter
        kids = [c for c in children(nid) if c in vis_set]
        if not kids:
            pos = float(counter)
            counter += 1
            x_pos[nid] = pos
            return pos
        child_xs = [_assign(c) for c in kids]
        pos = 0.5 * (child_xs[0] + child_xs[-1])
        x_pos[nid] = pos
        return pos

    _assign(0)
    span = max(float(counter - 1), 1.0)
    return {nid: (0.5 if counter <= 1 else val / span) for nid, val in x_pos.items()}


def _dsu_find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _boruvka_best_edges(
    edges: np.ndarray,
    weights: np.ndarray,
    rounds: np.ndarray,
    parent: list[int],
) -> dict[int, tuple[float, int]]:
    best: dict[int, tuple[float, int]] = {}
    for idx in range(int(edges.shape[0])):
        if rounds[idx] != 0:
            continue
        ru, rv = _dsu_find(parent, int(edges[idx, 0])), _dsu_find(parent, int(edges[idx, 1]))
        if ru == rv:
            continue
        w = float(weights[idx])
        if ru not in best or w < best[ru][0]:
            best[ru] = (w, idx)
        if rv not in best or w < best[rv][0]:
            best[rv] = (w, idx)
    return best


def _boruvka_edge_rounds(edges: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Assign each MST edge its Borůvka merge round (1-based) and track component counts."""
    n_edges = int(edges.shape[0])
    n_comps = n_edges + 1
    parent = list(range(n_comps))
    rounds = np.zeros(n_edges, dtype=np.int64)
    comp_counts = [n_comps]
    rnd = 0
    while n_comps > 1:
        best = _boruvka_best_edges(edges, weights, rounds, parent)
        if not best:
            break
        rnd += 1
        merges = 0
        for _w, idx in best.values():
            ru, rv = _dsu_find(parent, int(edges[idx, 0])), _dsu_find(parent, int(edges[idx, 1]))
            if ru != rv:
                parent[ru] = rv
                rounds[idx] = rnd
                merges += 1
        if merges == 0:
            break
        n_comps -= merges
        comp_counts.append(n_comps)
    return rounds, comp_counts


def _draw_mst_round_panel(
    parts: list[str],
    result: MstResult,
    pts: Points,
    rounds: np.ndarray,
    rect: _Rect,
    max_points: int,
    *,
    only_first_round: bool,
) -> None:
    title = (
        "Borůvka round 1 (local components)"
        if only_first_round
        else "Converged MST (later bridges in red)"
    )
    _panel_bg(parts, rect, title=title)
    plot_rect = (rect[0], rect[1] + 18.0, rect[2], max(rect[3] - 18.0, 40.0))
    xf = _Transform2D.from_points(plot_rect, pts, isotropic=True)
    limit = min(result.edges.shape[0], max_points * 2)
    for idx in range(limit):
        r = int(rounds[idx])
        if only_first_round and r != 1:
            continue
        u, v = int(result.edges[idx, 0]), int(result.edges[idx, 1])
        is_bridge = r >= 2
        stroke = "#d63031" if is_bridge else "#0984e3"
        sw = 2.1 if is_bridge else 1.4
        style = f'stroke="{stroke}" stroke-width="{sw:.2f}" stroke-opacity="0.86"'
        _line(parts, *xf.at(pts, u), *xf.at(pts, v), style)
    xf.scatter(parts, pts, max_points)


def _draw_boruvka_contraction_panel(
    parts: list[str],
    comp_counts: list[int],
    rect: _Rect,
) -> None:
    _panel_bg(parts, rect, title="Borůvka component contraction across rounds")
    x0, y0, w, h = rect
    pad_x, top_y, bot_y = 32.0, y0 + 38.0, y0 + h - 26.0
    n_steps = len(comp_counts)
    span_x = max(w - 2.0 * pad_x, 20.0)
    span_y = max(bot_y - top_y, 20.0)
    max_c = max(comp_counts[0], 1)
    pts_xy = [
        (
            x0 + pad_x + (0.5 if n_steps <= 1 else i / (n_steps - 1)) * span_x,
            bot_y - (c / max_c) * span_y,
        )
        for i, c in enumerate(comp_counts)
    ]
    if len(pts_xy) >= 2:
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts_xy)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="#0984e3" stroke-width="2.0"/>')
    for i, ((px, py), cnt) in enumerate(zip(pts_xy, comp_counts, strict=True)):
        col = "#d63031" if i == n_steps - 1 else "#0984e3"
        _circle(parts, px, py, 4.2, f'fill="{col}" stroke="#ffffff" stroke-width="1.2"')
        _text(parts, px, py - 8.0, cnt, "mt-lbl", ' style="font-weight:600"')
        _text(parts, px, y0 + h - 9.0, f"r{i}", "mt-sub", ' text-anchor="middle"')


def _render_mst_svg(result: MstResult, opts: _SvgOpts) -> str:
    n_edges = int(result.edges.shape[0])
    header = "MstResult (Dual-Tree Borůvka)"
    sub = (
        f"edges={n_edges}, total_weight={result.total_weight:.4g}, "
        f"rounds={result.stats.rounds}, base_cases={result.stats.base_cases}, "
        f"prunes={result.stats.prunes}"
    )
    if n_edges == 0:
        return _render_empty_svg(header, f"empty spanning tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    rounds, comp_counts = _boruvka_edge_rounds(result.edges, result.weights)
    if result.points is not None and result.points.shape[1] == 2:
        left, right = _split_rect(body)
        _draw_mst_round_panel(
            parts, result, result.points, rounds, left, opts.max_points, only_first_round=True
        )
        _draw_mst_round_panel(
            parts, result, result.points, rounds, right, opts.max_points, only_first_round=False
        )
    else:
        _draw_boruvka_contraction_panel(parts, comp_counts, body)
    return _close_svg(parts)


def _draw_nn_descent_graph_panel(
    parts: list[str],
    pts: Points,
    edges: np.ndarray,
    rect: _Rect,
    title: str,
    edge_style: str,
    max_points: int,
) -> None:
    _panel_bg(parts, rect, title=title)
    plot_rect = (rect[0], rect[1] + 18.0, rect[2], max(rect[3] - 18.0, 40.0))
    xf = _Transform2D.from_points(plot_rect, pts, isotropic=True)
    n_draw = min(pts.shape[0], max_points)
    _draw_point_edges(parts, xf, pts, _edges_within(edges, n_draw), edge_style)
    xf.scatter(parts, pts[:n_draw], n_draw, r=2.2)


def _draw_nn_descent_schematic(parts: list[str], rect: _Rect) -> None:
    """Render a minimal conceptual schematic for non-2D NN-Descent indices."""
    left, right = _split_rect(rect)
    _panel_bg(parts, left, title="1. Local join (neighbors of neighbors)")
    _panel_bg(parts, right, title="2. RNG occlusion pruning")
    lx, ly, lw, lh = left
    u = (lx + 0.5 * lw, ly + 0.36 * lh)
    p = (lx + 0.28 * lw, ly + 0.72 * lh)
    q = (lx + 0.72 * lw, ly + 0.72 * lh)
    _line(parts, *u, *p, 'stroke="#0984e3" stroke-width="1.6"')
    _line(parts, *u, *q, 'stroke="#0984e3" stroke-width="1.6"')
    _line(parts, *p, *q, 'stroke="#d63031" stroke-width="1.7" stroke-dasharray="4,3"')
    for pt, lbl, col in ((u, "u", "#0f172a"), (p, "p", "#0984e3"), (q, "q", "#0984e3")):
        _circle(parts, *pt, 10.0, f'fill="{col}" stroke="#ffffff" stroke-width="1.2"')
        _text(parts, pt[0], pt[1] + 3.0, lbl, "mt-nlbl")

    rx, ry, rw, rh = right
    ru = (rx + 0.22 * rw, ry + 0.60 * rh)
    rw_pt = (rx + 0.52 * rw, ry + 0.42 * rh)
    rv = (rx + 0.80 * rw, ry + 0.62 * rh)
    _line(parts, *ru, *rw_pt, 'stroke="#16a34a" stroke-width="1.8"')
    _line(parts, *rw_pt, *rv, 'stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="3,2"')
    _line(parts, *ru, *rv, 'stroke="#d63031" stroke-width="1.5" stroke-dasharray="4,3"')
    for pt, lbl, col in ((ru, "u", "#0f172a"), (rw_pt, "w", "#16a34a"), (rv, "v", "#64748b")):
        _circle(parts, *pt, 10.0, f'fill="{col}" stroke="#ffffff" stroke-width="1.2"')
        _text(parts, pt[0], pt[1] + 3.0, lbl, "mt-nlbl")


def _render_nn_descent_svg(index: NNDescent, opts: _SvgOpts) -> str:
    struct = index.structure()
    header = f"NNDescent (metric={struct.metric})"
    st = struct.stats
    sub = (
        f"n={struct.n_points}, k={struct.k}, iters={st.iterations}, "
        f"rp_trees={st.n_trees}, search_edges={st.search_graph_edges}"
    )
    if struct.n_points == 0 or struct.k == 0:
        return _render_empty_svg(header, f"empty graph ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    pts = struct.points
    if pts is not None and pts.shape[0] > 0 and pts.shape[1] == 2:
        left, right = _split_rect(body)
        n_draw = min(pts.shape[0], opts.max_points)
        k_draw = min(struct.k, 5)
        rows = np.repeat(np.arange(n_draw), k_draw)
        knn_edges = np.column_stack((rows, struct.neighbor_indices[:n_draw, :k_draw].ravel()))
        search_csr = index.search_graph()
        search_edges = _csr_edges(search_csr.indptr, search_csr.indices, per_row=4)
        _draw_nn_descent_graph_panel(
            parts,
            pts,
            knn_edges,
            left,
            "Converged k-NN graph",
            'stroke="#0984e3" stroke-width="0.9" opacity="0.38"',
            opts.max_points,
        )
        _draw_nn_descent_graph_panel(
            parts,
            pts,
            search_edges,
            right,
            "RNG-diversified search graph",
            'stroke="#d63031" stroke-width="1.15" opacity="0.58"',
            opts.max_points,
        )
    else:
        _draw_nn_descent_schematic(parts, body)
    return _close_svg(parts)


def _draw_radius_2d_panel(
    parts: list[str],
    graph: RadiusGraph,
    pts: Points,
    rect: _Rect,
    max_points: int,
) -> None:
    _panel_bg(parts, rect)
    xf = _Transform2D.from_points(rect, pts)
    edges = _csr_edges(graph.indptr, graph.indices)
    edges = edges[edges[:, 1] > edges[:, 0]][: max_points * 4]
    style = 'stroke="#0984e3" stroke-width="0.9" stroke-opacity="0.35"'
    _draw_point_edges(parts, xf, pts, edges, style)
    xf.scatter(parts, pts, max_points)


def _render_radius_svg(graph: RadiusGraph, opts: _SvgOpts) -> str:
    n_rows = graph.num_rows
    header = "RadiusGraph (CSR)"
    stats_txt = (
        f", base_cases={graph.stats.base_cases}, prunes={graph.stats.prunes}"
        if graph.stats is not None
        else ""
    )
    sub = f"rows={n_rows}, nnz={graph.nnz}{stats_txt}"
    if n_rows == 0:
        return _render_empty_svg(header, f"empty graph ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    degrees = np.diff(graph.indptr).astype(np.float64)
    if graph.points is not None and graph.points.shape[1] == 2 and graph.points.shape[0] == n_rows:
        left, right = _split_rect(body)
        _draw_radius_2d_panel(parts, graph, graph.points, left, opts.max_points)
        _draw_histogram_panel(parts, degrees, "Degree distribution", right)
    else:
        _draw_histogram_panel(parts, degrees, "Degree distribution", body)
    return _close_svg(parts)


def _cover_children_map(struct: CoverTreeStructure) -> list[list[int]]:
    children: list[list[int]] = [[] for _ in range(struct.n_nodes)]
    for nid in range(1, struct.n_nodes):
        pid = int(struct.parent[nid])
        if pid >= 0:
            children[pid].append(nid)
    return children


def _cover_level_coords(
    struct: CoverTreeStructure,
    visible: list[int],
    children: list[list[int]],
    rect: _Rect,
) -> tuple[dict[int, tuple[float, float]], list[tuple[int, float]]]:
    x0, y0, w, h = rect
    x_norm = _balanced_tree_x(children.__getitem__, visible)
    levels = sorted({int(struct.level[n]) for n in visible}, reverse=True)
    lvl_rank = {lvl: idx for idx, lvl in enumerate(levels)}
    left_margin, pad_r, pad_y = 36.0, 16.0, 22.0
    span_x, span_y = max(w - left_margin - pad_r, 1.0), max(h - 2.0 * pad_y, 1.0)
    denom_y = max(len(levels) - 1, 1)

    level_ys = [(lvl, y0 + pad_y + (idx / denom_y) * span_y) for idx, lvl in enumerate(levels)]
    coords: dict[int, tuple[float, float]] = {}
    for nid in visible:
        fx = x_norm[nid]
        fy = 0.0 if len(levels) == 1 else lvl_rank[int(struct.level[nid])] / denom_y
        coords[nid] = (x0 + left_margin + fx * span_x, y0 + pad_y + fy * span_y)
    return coords, level_ys


def _draw_cover_hierarchy_panel(
    parts: list[str],
    struct: CoverTreeStructure,
    children: list[list[int]],
    rect: _Rect,
    max_nodes: int,
) -> None:
    _panel_bg(parts, rect)
    x0, _, w, _ = rect
    visible, _ = _bfs_nodes(children.__getitem__, max_nodes)
    coords, level_ys = _cover_level_coords(struct, visible, children, rect)
    for lvl, ly in level_ys:
        dash = 'stroke="#e2e8f0" stroke-width="0.8" stroke-dasharray="2,3"'
        _line(parts, x0 + 30.0, ly, x0 + w - 8.0, ly, dash)
        _text(parts, x0 + 6.0, ly + 3.0, f"i={lvl}", "mt-sub")
    _draw_tree_edges(parts, coords, visible, lambda n: int(struct.parent[n]))
    radius = 8.5 if len(visible) <= 31 else 6.0
    for nid in visible:
        cx, cy = coords[nid]
        lvl = int(struct.level[nid])
        style = f'fill="{_axis_color(abs(lvl))}" stroke="#ffffff" stroke-width="1"'
        _circle(parts, cx, cy, radius, style)
        if radius >= 8.0:
            _text(parts, cx, cy + 3.0, lvl, "mt-nlbl")


def _draw_cover_2d_panel(
    parts: list[str],
    struct: CoverTreeStructure,
    children: list[list[int]],
    rect: _Rect,
    opts: _SvgOpts,
) -> None:
    clip_id = "mt-clip-cover-2d"
    _panel_bg(parts, rect, clip_id=clip_id)
    pts = struct.points
    xf = _Transform2D.from_points(rect, pts, pad=22.0, isotropic=True)
    visible, depths = _bfs_nodes(children.__getitem__, opts.max_nodes)
    pos = {nid: xf.at(pts, int(struct.point_ids[nid])) for nid in visible}

    parts.append(f'<g clip-path="url(#{clip_id})">')
    for nid in visible:
        md = float(struct.max_dist[nid])
        if md <= 0.0 or depths[nid] > 3:
            continue
        color = _axis_color(abs(int(struct.level[nid])))
        style = f'fill="{color}" fill-opacity="0.06" stroke="{color}" '
        style += 'stroke-width="1.1" stroke-opacity="0.58" stroke-dasharray="3,2"'
        _circle(parts, *pos[nid], md * xf.sx, style)
    _draw_tree_edges(parts, pos, visible[1:], lambda n: int(struct.parent[n]))
    xf.scatter(parts, pts, opts.max_points)
    parts.append("</g>")


def _render_covertree_svg(tree: CoverTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = f"CoverTree ({tree.metric}, base={tree.base:g})"
    sub = f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    children = _cover_children_map(struct)
    if struct.dim == 2 and struct.points.shape[0] == struct.n_points:
        left, right = _split_rect(body)
        _draw_cover_2d_panel(parts, struct, children, left, opts)
        _draw_cover_hierarchy_panel(parts, struct, children, right, opts.max_nodes)
    else:
        _draw_cover_hierarchy_panel(parts, struct, children, body, opts.max_nodes)
    return _close_svg(parts)


def _draw_quad_cells_panel(
    parts: list[str],
    struct: QuadTreeStructure,
    rect: _Rect,
    opts: _SvgOpts,
) -> None:
    _panel_bg(parts, rect)
    rcx, rcy = float(struct.cell_centers[0, 0]), float(struct.cell_centers[0, 1])
    side = float(struct.cell_sides[0]) or 1.0
    xf = _Transform2D.from_bounds(
        rect, rcx - 0.5 * side, rcx + 0.5 * side, rcy - 0.5 * side, rcy + 0.5 * side, isotropic=True
    )
    for nid in range(min(struct.n_nodes, opts.max_nodes * 4)):
        cx, cy = float(struct.cell_centers[nid, 0]), float(struct.cell_centers[nid, 1])
        s = float(struct.cell_sides[nid])
        rx, ry = xf.xy(cx - 0.5 * s, cy + 0.5 * s)
        rw = max(s * xf.sx, 1.0)
        opacity = max(0.22, 0.72 - 0.08 * int(struct.depth[nid]))
        style = f'fill="none" stroke="#0984e3" stroke-width="1.0" stroke-opacity="{opacity:.2f}"'
        _rect(parts, rx, ry, rw, rw, style)

    # Highlight weighted centroids for internal nodes in top 3 levels.
    weight_scale = abs(float(struct.total_weight[0])) or 1.0
    for nid in range(1, min(struct.n_nodes, opts.max_nodes)):
        if int(struct.depth[nid]) > 3 or int(struct.counts[nid]) <= 1:
            continue
        mx, my = xf.xy(float(struct.centroids[nid, 0]), float(struct.centroids[nid, 1]))
        mr = 2.5 + 3.5 * float(np.sqrt(abs(float(struct.total_weight[nid])) / weight_scale))
        style = 'fill="#d63031" fill-opacity="0.30" stroke="#d63031" stroke-width="0.9"'
        _circle(parts, mx, my, mr, style)
    pt_r = 2.4 if struct.points.shape[0] <= 200 else 1.6
    xf.scatter(parts, struct.points, opts.max_points, r=pt_r)


def _quad_children(struct: QuadTreeStructure, nid: int) -> list[int]:
    return [int(c) for c in struct.children[nid] if int(c) >= 0]


def _draw_quad_hierarchy_panel(
    parts: list[str],
    struct: QuadTreeStructure,
    rect: _Rect,
    max_nodes: int,
) -> None:
    _panel_bg(parts, rect)
    x0, y0, w, h = rect
    visible, _ = _bfs_nodes(lambda n: _quad_children(struct, n), max_nodes)
    x_norm = _balanced_tree_x(lambda n: _quad_children(struct, n), visible)
    max_d = max((int(struct.depth[n]) for n in visible), default=0)
    pad_x, pad_y = 18.0, 22.0
    span_x, span_y = max(w - 2.0 * pad_x, 1.0), max(h - 2.0 * pad_y, 1.0)
    coords = {
        nid: (
            x0 + pad_x + x_norm[nid] * span_x,
            y0 + pad_y + (0.0 if max_d == 0 else int(struct.depth[nid]) / max_d) * span_y,
        )
        for nid in visible
    }
    _draw_tree_edges(parts, coords, visible, lambda n: int(struct.parent[n]))
    radius = 9.5 if len(visible) <= 31 else 6.5
    for nid in visible:
        cx, cy = coords[nid]
        is_leaf = not _quad_children(struct, nid)
        if is_leaf:
            _circle(parts, cx, cy, radius, 'class="mt-leaf"')
            if radius >= 8.5:
                _text(parts, cx, cy + 3.0, int(struct.counts[nid]), "mt-lbl")
        else:
            _circle(parts, cx, cy, radius, 'fill="#0984e3" stroke="#ffffff" stroke-width="1"')
            if radius >= 8.5:
                _text(parts, cx, cy + 3.0, int(struct.counts[nid]), "mt-nlbl")


def _render_quadtree_svg(tree: QuadTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = f"QuadTree (leaf_size={tree.leaf_size}, max_depth={tree.max_depth})"
    sub = f"n={struct.n_points}, nodes={struct.n_nodes}, height={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    left, right = _split_rect(body)
    _draw_quad_cells_panel(parts, struct, left, opts)
    _draw_quad_hierarchy_panel(parts, struct, right, opts.max_nodes)
    return _close_svg(parts)


def _draw_segment_node_box(
    parts: list[str],
    nid: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    lo_i: int,
    hi_i: int,
    val: float,
    active: bool,
    is_leaf_row: bool,
) -> None:
    fill = "#cbd5e1" if not active else ("#00b894" if is_leaf_row else "#0984e3")
    style = f'rx="4" fill="#ffffff" stroke="{fill}" stroke-width="1.3"'
    _rect(parts, cx - 0.5 * bw, cy - 0.5 * bh, bw, bh, style)
    if not (active and np.isfinite(val)):
        return
    lbl = f"{val:.3g}"
    if bw >= 52.0:
        span_attrs = ' text-anchor="middle" style="font-size:8px"'
        _text(parts, cx, cy - 2.5, f"#{nid} [{lo_i},{hi_i})", "mt-sub", span_attrs)
        _text(parts, cx, cy + 9.0, lbl, "mt-lbl", ' style="font-weight:600"')
    else:
        _text(parts, cx, cy + 3.0, lbl, "mt-lbl")


def _draw_segment_heap_panel(
    parts: list[str],
    struct: SegmentTreeStructure,
    rect: _Rect,
) -> None:
    _panel_bg(parts, rect)
    x0, y0, w, h = rect
    max_levels = min(struct.cap.bit_length(), 4)
    pad_x, pad_y = 16.0, 22.0
    span_x, span_y = max(w - 2.0 * pad_x, 20.0), max(h - 2.0 * pad_y, 20.0)
    denom_y = max(max_levels - 1, 1)

    coords = {
        (1 << lvl) + j: (
            x0 + pad_x + ((j + 0.5) / (1 << lvl)) * span_x,
            y0 + pad_y + (lvl / denom_y) * span_y,
        )
        for lvl in range(max_levels)
        for j in range(1 << lvl)
    }
    _draw_tree_edges(parts, coords, range(2, 1 << max_levels), lambda n: n >> 1)

    bh = 26.0 if max_levels <= 4 else 20.0
    for lvl in range(max_levels):
        count = 1 << lvl
        seg_len = max(struct.cap >> lvl, 1)
        bw = min(max(span_x / count - 6.0, 18.0), 86.0)
        for j in range(count):
            nid = count + j
            lo_i = j * seg_len
            _draw_segment_node_box(
                parts,
                nid,
                *coords[nid],
                bw,
                bh,
                lo_i,
                min(lo_i + seg_len, struct.n),
                float(struct.tree_values[nid]),
                lo_i < struct.n,
                lvl == max_levels - 1,
            )


def _draw_value_bars_panel(
    parts: list[str],
    values: np.ndarray,
    label: str,
    rect: _Rect,
) -> None:
    _panel_bg(parts, rect, title=label)
    if values.size == 0:
        return
    x0, y0, w, h = rect
    shown = values[:: max(1, values.size // 48)]
    lo, hi = min(0.0, float(np.min(shown))), max(0.0, float(np.max(shown)))
    span = hi - lo if hi > lo else 1.0
    pad_x = 14.0
    bot_y = y0 + h - 16.0
    area_h = max(bot_y - (y0 + 28.0), 10.0)
    zero_y = bot_y - ((0.0 - lo) / span) * area_h
    _line(parts, x0 + pad_x, zero_y, x0 + w - pad_x, zero_y, 'stroke="#94a3b8" stroke-width="0.9"')
    bar_w = max((w - 2.0 * pad_x) / len(shown), 1.5)
    for i, v in enumerate(shown):
        vy = bot_y - ((float(v) - lo) / span) * area_h
        color = "#0984e3" if float(v) >= 0.0 else "#d63031"
        x, bar_h = x0 + pad_x + i * bar_w + 0.8, max(abs(zero_y - vy), 1.2)
        style = f'fill="{color}" fill-opacity="0.78" rx="1"'
        _rect(parts, x, min(vy, zero_y), max(bar_w - 1.6, 1.0), bar_h, style)


def _collect_canonical_nodes(
    left: int,
    right: int,
    idx: int,
    owners: dict[int, list[int]],
) -> None:
    while left < right:
        if left & 1:
            owners.setdefault(left, []).append(idx)
            left += 1
        if right & 1:
            right -= 1
            owners.setdefault(right, []).append(idx)
        left >>= 1
        right >>= 1


def _elementary_canonical_owners(
    endpoints: np.ndarray,
    intervals: np.ndarray | None,
    values: np.ndarray,
    cap: int,
) -> dict[int, list[int]]:
    """Map canonical heap node indices to the interval IDs stored at each node."""
    owners: dict[int, list[int]] = {}
    if intervals is None or intervals.size == 0 or endpoints.size == 0:
        return owners
    m = endpoints.size
    for idx in range(intervals.shape[0]):
        i_lo = min(int(np.searchsorted(endpoints, float(intervals[idx, 0]))), m - 1)
        i_hi = min(int(np.searchsorted(endpoints, float(intervals[idx, 1]))), m - 1)
        l_leaf = 2 * i_lo + (1 if i_lo < i_hi and float(values[2 * i_lo]) == 0.0 else 0)
        r_leaf = 2 * i_hi + (0 if i_lo < i_hi and float(values[2 * i_hi]) == 0.0 else 1)
        _collect_canonical_nodes(cap + l_leaf, cap + r_leaf, idx, owners)
    return owners


def _elementary_span_label(endpoints: np.ndarray, lo_i: int, hi_i: int) -> str:
    """Format the real-line span S_v for elementary leaves `[lo_i, hi_i)`."""
    last_i = hi_i - 1
    if lo_i == last_i and lo_i % 2 == 0:
        return f"[{float(endpoints[lo_i // 2]):.3g}]"
    l_br = "[" if lo_i % 2 == 0 else "("
    r_br = "]" if last_i % 2 == 0 else ")"
    l_val = float(endpoints[lo_i // 2])
    r_idx = last_i // 2 if last_i % 2 == 0 else last_i // 2 + 1
    return f"{l_br}{l_val:.3g},{float(endpoints[r_idx]):.3g}{r_br}"


def _draw_elementary_axis(
    parts: list[str],
    endpoints: np.ndarray,
    values: np.ndarray,
    to_x: Callable[[float], float],
    x0: float,
    w: float,
    pad_x: float,
    top_y: float,
    axis_y: float,
) -> None:
    show_all = endpoints.size <= 10
    for i, ep in enumerate(endpoints):
        px = to_x(ep)
        grid = 'stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="2.5,2.5" opacity="0.7"'
        _line(parts, px, top_y, px, axis_y + 4, grid)
        if show_all or i in (0, endpoints.size - 1):
            _text(parts, px, axis_y + 16, f"{float(ep):.3g}", "mt-lbl", ' style="font-size:8.5px"')
    axis_style = 'stroke="#64748b" stroke-width="1.2"'
    _line(parts, x0 + pad_x - 6, axis_y, x0 + w - pad_x + 6, axis_y, axis_style)
    gap_style = 'stroke="#00b894" stroke-width="4.2" stroke-linecap="butt" opacity="0.85"'
    for i in range(endpoints.size - 1):
        if float(values[2 * i + 1]) > 0.0:
            _line(parts, to_x(endpoints[i]), axis_y, to_x(endpoints[i + 1]), axis_y, gap_style)
    for i, ep in enumerate(endpoints):
        if float(values[2 * i]) > 0.0:
            dot = 'fill="#00b894" stroke="var(--mt-bg,#ffffff)" stroke-width="1"'
            _circle(parts, to_x(ep), axis_y, 3.2, dot)


def _draw_elementary_interval_lanes(
    parts: list[str],
    intervals: np.ndarray | None,
    to_x: Callable[[float], float],
    x_max: float,
    top_y: float,
    axis_y: float,
) -> None:
    if intervals is None or intervals.size == 0:
        return
    shown = min(int(intervals.shape[0]), 10)
    lane_h = max((axis_y - top_y - 12.0) / max(shown, 1), 12.0)
    for idx in range(shown):
        ax, bx = to_x(intervals[idx, 0]), to_x(intervals[idx, 1])
        iy = top_y + 10.0 + idx * lane_h
        col = _axis_color(idx)
        lbl_attrs = f' style="font-size:8.5px;fill:{col};font-weight:600"'
        if abs(bx - ax) < 1.5:
            _circle(parts, ax, iy, 5.5, f'fill="none" stroke="{col}" stroke-width="1.6"')
            _circle(parts, ax, iy, 2.8, f'fill="{col}"')
            _text(parts, min(ax + 15.0, x_max), iy + 3.0, f"I{idx}", "mt-lbl", lbl_attrs)
        else:
            _line(
                parts, ax, iy, bx, iy, f'stroke="{col}" stroke-width="3.2" stroke-linecap="round"'
            )
            _circle(parts, ax, iy, 3.0, f'fill="{col}"')
            _circle(parts, bx, iy, 3.0, f'fill="{col}"')
            _text(parts, 0.5 * (ax + bx), iy - 5.0, f"I{idx}", "mt-lbl", lbl_attrs)


def _draw_elementary_intervals_panel(
    parts: list[str],
    struct: SegmentTreeStructure,
    rect: _Rect,
) -> None:
    endpoints = struct.endpoints
    if endpoints is None or endpoints.size == 0:
        return
    _panel_bg(parts, rect, title="Intervals and elementary partition E")
    x0, y0, w, h = rect
    lo, hi = float(endpoints[0]), float(endpoints[-1])
    span = hi - lo if hi > lo else 1.0
    pad_x, top_y, axis_y = 18.0, y0 + 28.0, y0 + h - 26.0
    usable_w = max(w - 2.0 * pad_x, 20.0)

    def to_x(v: float) -> float:
        return x0 + pad_x + ((float(v) - lo) / span) * usable_w

    _draw_elementary_axis(parts, endpoints, struct.values, to_x, x0, w, pad_x, top_y, axis_y)
    _draw_elementary_interval_lanes(parts, struct.intervals, to_x, x0 + w - 16.0, top_y, axis_y)


def _draw_elementary_node(
    parts: list[str],
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    label: str,
    owners: list[int],
    is_leaf: bool,
) -> None:
    stroke = _axis_color(owners[0]) if owners else ("#334155" if is_leaf else "#94a3b8")
    style = f'rx="4" fill="var(--mt-bg,#ffffff)" stroke="{stroke}" '
    style += f'stroke-width="{1.7 if owners else 1.1:.1f}"'
    _rect(parts, cx - 0.5 * bw, cy - 0.5 * bh, bw, bh, style)
    if bw >= 22.0:
        attrs = f' style="font-size:8px;font-weight:{"600" if owners else "400"}"'
        _text(parts, cx, cy + (1.5 if owners else 3.0), html.escape(label), "mt-lbl", attrs)
    if not owners:
        return
    shown = owners[:4]
    start_x = cx - 0.5 * (len(shown) - 1) * 6.5
    dy = cy + 0.5 * bh - 3.2
    for k, iid in enumerate(shown):
        _circle(parts, start_x + k * 6.5, dy, 2.2, f'fill="{_axis_color(iid)}"')


def _draw_elementary_tree_panel(
    parts: list[str],
    struct: SegmentTreeStructure,
    rect: _Rect,
) -> None:
    endpoints = struct.endpoints
    if endpoints is None or endpoints.size == 0:
        return
    _panel_bg(parts, rect, title="Binary tree T(E) and canonical cover nodes")
    x0, y0, w, h = rect
    max_levels = min(struct.cap.bit_length(), 5)
    pad_x, top_y = 14.0, y0 + 34.0
    span_x, span_y = max(w - 2.0 * pad_x, 20.0), max((y0 + h - 18.0) - top_y, 20.0)
    denom_y = max(max_levels - 1, 1)
    n = struct.n

    coords: dict[int, tuple[float, float]] = {}
    spans: dict[int, tuple[int, int]] = {}
    for lvl in range(max_levels):
        count = 1 << lvl
        seg_len = max(struct.cap >> lvl, 1)
        cy = top_y + (lvl / denom_y) * span_y
        for j in range(count):
            lo_i = j * seg_len
            if lo_i >= n:
                continue
            hi_i = min(lo_i + seg_len, n)
            nid = count + j
            coords[nid] = (x0 + pad_x + ((lo_i + hi_i) / (2.0 * n)) * span_x, cy)
            spans[nid] = (lo_i, hi_i)

    _draw_tree_edges(parts, coords, range(2, 1 << max_levels), lambda n: n >> 1)
    owners_map = _elementary_canonical_owners(
        endpoints, struct.intervals, struct.values, struct.cap
    )
    bh = 21.0 if max_levels <= 5 else 18.0
    for nid, (cx, cy) in coords.items():
        lo_i, hi_i = spans[nid]
        is_leaf = nid >= struct.cap and hi_i - lo_i == 1
        bw = min(max(((hi_i - lo_i) / n) * span_x - 3.0, 14.0), 42.0 if is_leaf else 46.0)
        _draw_elementary_node(
            parts,
            cx,
            cy,
            bw,
            bh,
            _elementary_span_label(endpoints, lo_i, hi_i),
            owners_map.get(nid, []),
            is_leaf,
        )


def _render_segment_tree_svg(tree: SegmentTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    if struct.endpoints is not None and struct.endpoints.size > 0:
        n_iv = int(struct.intervals.shape[0]) if struct.intervals is not None else 0
        header = "SegmentTree (elementary intervals)"
        sub = f"m={struct.endpoints.size} endpoints, {struct.n} leaves, {n_iv} intervals"
        parts, body = _open_card(opts, header, sub, top_y=50.0, bot_pad=12.0)
        left, right = _split_rect(body, 0.45)
        _draw_elementary_intervals_panel(parts, struct, left)
        _draw_elementary_tree_panel(parts, struct, right)
        return _close_svg(parts)

    header = f"SegmentTree (op={struct.op})"
    sub = f"n={struct.n}, cap={struct.cap}"
    if struct.n == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    left, right = _split_rect(body, 0.64)
    _draw_segment_heap_panel(parts, struct, left)
    _draw_value_bars_panel(parts, struct.values, "Leaf array values", right)
    return _close_svg(parts)


def _centered_interval_nodes(
    intervals: Points,
) -> tuple[list[tuple[float, int, int, int, int]], dict[int, int]]:
    """Reconstruct centered split nodes `(split, parent, depth, count, left_flag)` and owners."""
    nodes: list[tuple[float, int, int, int, int]] = []
    owners: dict[int, int] = {}

    def _build(ids: list[int], parent: int, depth: int, side: int) -> None:
        if not ids:
            return
        pts = np.sort(intervals[ids].ravel())
        split = float(pts[pts.size // 2])
        left_ids: list[int] = []
        right_ids: list[int] = []
        center_ids: list[int] = []
        for idx in ids:
            lo, hi = float(intervals[idx, 0]), float(intervals[idx, 1])
            if hi < split:
                left_ids.append(idx)
            elif lo > split:
                right_ids.append(idx)
            else:
                center_ids.append(idx)
        nid = len(nodes)
        nodes.append((split, parent, depth, len(center_ids), side))
        for idx in center_ids:
            owners[idx] = nid
        _build(left_ids, nid, depth + 1, -1)
        _build(right_ids, nid, depth + 1, 1)

    _build(list(range(intervals.shape[0])), -1, 0, 0)
    return nodes, owners


def _draw_interval_tracks(
    parts: list[str],
    struct: IntervalTreeStructure,
    nodes: list[tuple[float, int, int, int, int]],
    owners: dict[int, int],
    rect: _Rect,
    max_items: int,
) -> None:
    _panel_bg(parts, rect)
    x0, y0, w, h = rect
    pad_x, pad_top, pad_bot = 16.0, 22.0, 24.0
    lo, hi = float(struct.endpoints[0]), float(struct.endpoints[-1])
    if struct.points.size > 0:
        lo, hi = min(lo, float(np.min(struct.points))), max(hi, float(np.max(struct.points)))
    scale = (w - 2.0 * pad_x) / (hi - lo if hi > lo else 1.0)
    ox = x0 + pad_x

    for nid, (split, _par, depth, _cnt, _side) in enumerate(nodes[:7]):
        if depth > 2:
            continue
        sx = ox + (split - lo) * scale
        color = _axis_color(nid)
        dash = f'stroke="{color}" stroke-width="1.2" stroke-opacity="0.65" stroke-dasharray="4,2"'
        _line(parts, sx, y0 + pad_top - 4.0, sx, y0 + h - pad_bot, dash)
        attrs = f' text-anchor="middle" style="fill:{color};font-size:8.5px"'
        _text(parts, sx, y0 + 13.0, f"x={split:.2g}", "mt-sub", attrs)

    shown = min(struct.n_intervals, max_items)
    track_h = max((h - pad_top - pad_bot) / max(shown, 1), 3.0)
    for idx in range(shown):
        x1 = ox + (float(struct.intervals[idx, 0]) - lo) * scale
        x2 = max(ox + (float(struct.intervals[idx, 1]) - lo) * scale, x1 + 3.0)
        ym = y0 + pad_top + (idx + 0.5) * track_h
        color = _axis_color(owners.get(idx, idx))
        _line(parts, x1, ym, x2, ym, f'stroke="{color}" stroke-width="2.6" stroke-linecap="round"')
        _circle(parts, x1, ym, 2.2, f'fill="{color}"')
        _circle(parts, x2, ym, 2.2, f'fill="{color}"')

    axis_y = y0 + h - pad_bot + 10.0
    _line(parts, ox, axis_y, x0 + w - pad_x, axis_y, 'stroke="#64748b" stroke-width="1"')
    if struct.points.size > 0:
        for pt in struct.points[:: max(1, struct.points.size // 200)]:
            px = ox + (float(pt) - lo) * scale
            parts.append(f'<circle class="mt-pt" cx="{px:.1f}" cy="{axis_y:.1f}" r="2.2"/>')


def _draw_interval_split_tree(
    parts: list[str],
    nodes: list[tuple[float, int, int, int, int]],
    rect: _Rect,
) -> None:
    _panel_bg(parts, rect)
    shown = min(len(nodes), 15)
    coords = _layout_by_depth([nodes[nid][2] for nid in range(shown)], rect, pad_x=24.0, pad_y=26.0)
    _draw_tree_edges(parts, coords, range(shown), lambda n: nodes[n][1])
    for nid, (cx, cy) in coords.items():
        split, _par, _d, cnt, _side = nodes[nid]
        pw, ph = 54.0, 22.0
        style = f'rx="5" fill="#ffffff" stroke="{_axis_color(nid)}" stroke-width="1.3"'
        _rect(parts, cx - 0.5 * pw, cy - 0.5 * ph, pw, ph, style)
        attrs = ' style="font-size:8.5px;font-weight:600"'
        _text(parts, cx, cy + 3.0, f"x={split:.2g} ({cnt})", "mt-lbl", attrs)


def _render_interval_tree_svg(tree: IntervalTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = "IntervalTree (centered)"
    sub = (
        f"intervals={struct.n_intervals}, endpoints={struct.endpoints.size}, "
        f"points={struct.points.size}"
    )
    if struct.n_intervals == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    nodes, owners = _centered_interval_nodes(struct.intervals)
    parts, body = _open_card(opts, header, sub)
    left, right = _split_rect(body, 0.56)
    _draw_interval_tracks(parts, struct, nodes, owners, left, max_items=24)
    _draw_interval_split_tree(parts, nodes, right)
    return _close_svg(parts)


def _draw_btree_hierarchy_panel(
    parts: list[str],
    struct: BTreeStructure,
    rect: _Rect,
    max_nodes: int,
) -> None:
    _panel_bg(parts, rect)
    shown = min(struct.n_nodes, max_nodes)
    coords = _layout_by_depth([int(struct.depth[nid]) for nid in range(shown)], rect)
    _draw_tree_edges(parts, coords, range(shown), lambda n: int(struct.parent[n]))
    pw, ph = (26.0, 16.0) if shown <= 24 else (16.0, 11.0)
    for nid, (cx, cy) in coords.items():
        fill = _axis_color(int(struct.depth[nid]))
        style = f'rx="4" fill="{fill}" stroke="#ffffff" stroke-width="1"'
        _rect(parts, cx - 0.5 * pw, cy - 0.5 * ph, pw, ph, style)
        if pw >= 24.0:
            _text(parts, cx, cy + 3.0, int(struct.key_counts[nid]), "mt-nlbl")


def _render_btree_svg(tree: BTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = f"BTree (order={struct.order})"
    sub = f"entries={struct.n_entries}, nodes={struct.n_nodes}, height={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    left, right = _split_rect(body)
    _draw_btree_hierarchy_panel(parts, struct, left, opts.max_nodes)
    _draw_histogram_panel(parts, struct.key_counts.astype(np.float64), "Keys per node", right)
    return _close_svg(parts)


def _greedy_prefix_size(n_points: int) -> int:
    return n_points if n_points <= 6 else min(10, max(5, n_points // 12))


def _draw_greedy_2d_panel(
    parts: list[str],
    struct: GreedyTreeStructure,
    rect: _Rect,
    max_points: int,
) -> int:
    clip_id = "mt-clip-greedy-2d"
    _panel_bg(parts, rect, clip_id=clip_id)
    pts = struct.points
    xf = _Transform2D.from_points(rect, pts, pad=22.0, isotropic=True)
    k = _greedy_prefix_size(struct.n_points)
    r_pack = 0.5 * float(struct.insertion_radii[k - 1]) if k >= 2 else 0.0
    r_cov = float(struct.insertion_radii[k]) if k < struct.n_points else 0.0

    parts.append(f'<g clip-path="url(#{clip_id})">')
    centers = [xf.at(pts, int(struct.permutation[rank])) for rank in range(k)]
    cover_style = 'fill="#0984e3" fill-opacity="0.06" stroke="#0984e3" '
    cover_style += 'stroke-width="0.8" stroke-opacity="0.30" stroke-dasharray="3,2"'
    pack_style = 'fill="#d63031" fill-opacity="0.11" stroke="#d63031" '
    pack_style += 'stroke-width="1.25" stroke-opacity="0.85"'
    # Draw covering disks of radius r_k (light tint) and disjoint packing balls of radius r_{k-1}/2.
    for cx, cy in centers:
        if r_cov > 0.0:
            _circle(parts, cx, cy, r_cov * xf.sx, cover_style)
        if r_pack > 0.0:
            _circle(parts, cx, cy, r_pack * xf.sx, pack_style)
    xf.scatter(parts, pts, max_points, r=2.0)
    for px, py in centers:
        _circle(parts, px, py, 4.0, 'fill="#d63031" stroke="#ffffff" stroke-width="1.0"')
    parts.append("</g>")
    label = f"P_{k}: packing r/2={r_pack:.2f} (red), covering r={r_cov:.2f}"
    _text(parts, rect[0] + 10.0, rect[1] + 15.0, label, "mt-sub")
    return k


def _render_greedy_tree_svg(tree: GreedyTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = f"GreedyTree ({tree.metric})"
    sub = f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}, height={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    radii = struct.insertion_radii[1:] if struct.n_points > 1 else np.zeros(0, dtype=np.float64)
    if struct.dim == 2 and struct.points.shape[0] == struct.n_points:
        left, right = _split_rect(body)
        k = _draw_greedy_2d_panel(parts, struct, left, opts.max_points)
        _draw_value_bars_panel(parts, radii, f"Greedy insertion radii r_i (k={k})", right)
    else:
        _draw_value_bars_panel(parts, radii, "Greedy insertion radii r_i", body)
    return _close_svg(parts)


def _draw_split_2d_panel(
    parts: list[str],
    struct: SplitTreeStructure,
    rect: _Rect,
    opts: _SvgOpts,
) -> None:
    _panel_bg(parts, rect)
    lo, hi = struct.aabb_mins[0], struct.aabb_maxs[0]
    xf = _Transform2D.from_bounds(
        rect, float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), isotropic=True
    )
    for nid in range(min(struct.n_nodes, opts.max_nodes * 3)):
        bx0, by0 = xf.xy(float(struct.aabb_mins[nid, 0]), float(struct.aabb_maxs[nid, 1]))
        bx1, by1 = xf.xy(float(struct.aabb_maxs[nid, 0]), float(struct.aabb_mins[nid, 1]))
        if bx1 - bx0 < 1.0 and by1 - by0 < 1.0:
            continue
        opacity = max(0.2, 0.72 - 0.08 * int(struct.depth[nid]))
        box = f'fill="none" stroke="#94a3b8" stroke-width="0.9" stroke-opacity="{opacity:.2f}"'
        _rect(parts, bx0, by0, max(bx1 - bx0, 1.0), max(by1 - by0, 1.0), box)
        sd = int(struct.split_dim[nid])
        if sd >= 0:
            sv = float(struct.split_val[nid])
            col = _axis_color(sd)
            if sd == 0:
                sx, _ = xf.xy(sv, 0.0)
                x1, y1, x2, y2 = sx, by0, sx, by1
            else:
                _, sy = xf.xy(0.0, sv)
                x1, y1, x2, y2 = bx0, sy, bx1, sy
            style = f'stroke="{col}" stroke-width="1.4" stroke-dasharray="3 2" '
            _line(parts, x1, y1, x2, y2, style + f'stroke-opacity="{opacity:.2f}"')
    xf.scatter(parts, struct.points, opts.max_points, r=2.4)


def _render_splittree_svg(tree: SplitTree, opts: _SvgOpts) -> str:
    struct = tree.structure()
    header = f"SplitTree (metric={tree.metric}, layout={tree.layout})"
    sub = f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}, h={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    if struct.dim == 2:
        _draw_split_2d_panel(parts, struct, body, opts)
    else:
        parts.append(
            f'<text class="mt-sub" x="16" y="{body[1] + 24:.1f}">'
            f"root enclosing radius = {tree.root_radius:.4g}</text>"
        )
    return _close_svg(parts)


def _draw_wspd_highlight(
    parts: list[str],
    wspd: Wspd,
    pts: Points,
    xf: _Transform2D,
) -> None:
    """Highlight one non-trivial well-separated pair with enclosing balls."""
    best_idx, best_score = -1, 0
    for idx in range(min(wspd.n_pairs, 256)):
        a_ids, b_ids = wspd.pair_points(idx)
        score = a_ids.size * b_ids.size
        if score > best_score:
            best_score, best_idx = score, idx
    if best_idx < 0:
        return
    a_ids, b_ids = wspd.pair_points(best_idx)
    centers: list[tuple[float, float]] = []
    for ids, col in ((a_ids, "#dc2626"), (b_ids, "#2563eb")):
        sub = pts[ids]
        c = 0.5 * (sub.min(axis=0) + sub.max(axis=0))
        rad = float(np.max(np.linalg.norm(sub - c, axis=1)))
        cx, cy = xf.xy(float(c[0]), float(c[1]))
        centers.append((cx, cy))
        style = f'fill="{col}" fill-opacity="0.14" stroke="{col}" stroke-width="1.6"'
        _circle(parts, cx, cy, max(rad * xf.sx, 5.0), style)
    dash = 'stroke="#0f172a" stroke-width="1.6" stroke-dasharray="4 3"'
    _line(parts, *centers[0], *centers[1], dash)


def _render_wspd_svg(wspd: Wspd, opts: _SvgOpts) -> str:
    header = f"Wspd (s={wspd.s:.3g}, pairs={wspd.n_pairs})"
    sub = f"n={wspd.n_points}, tree={type(wspd.tree).__name__}"
    if wspd.n_points == 0 or wspd.tree.dim != 2:
        return _render_empty_svg(header, sub, opts.width)
    pts = wspd.tree.points
    parts, body = _open_card(opts, header, sub)
    _panel_bg(parts, body)
    xf = _Transform2D.from_points(body, pts, pad=22.0, isotropic=True)
    edges, _ = wspd.representative_edges()
    edge_step = max(1, edges.shape[0] // 220) if edges.shape[0] > 220 else 1
    style = 'stroke="#94a3b8" stroke-width="0.9" stroke-opacity="0.45"'
    _draw_point_edges(parts, xf, pts, edges[::edge_step], style)
    _draw_wspd_highlight(parts, wspd, pts, xf)
    xf.scatter(parts, pts, opts.max_points, r=2.4)
    return _close_svg(parts)


def _render_cluster_hierarchy_svg(h: ClusterHierarchy, opts: _SvgOpts) -> str:
    header = "ClusterHierarchy"
    sub = f"n={h.n_points:,} · merges={max(0, h.n_points - 1):,}"
    if h.n_points <= 1:
        return _render_empty_svg(header, sub, opts.width)
    layout = h.to_dendrogram()
    parts, body = _open_card(opts, header, sub)
    _panel_bg(parts, body)
    x0, y0, w, hh = body
    pad_x, pad_top, pad_bot = 26.0, 18.0, 22.0
    max_x = max(float(h.n_points - 1), 1.0)
    max_h = max(float(np.max(layout.heights)), 1e-12)
    us_w, us_h = max(w - 2.0 * pad_x, 1.0), max(hh - pad_top - pad_bot, 1.0)
    for ic, dc in zip(layout.icoord, layout.dcoord, strict=True):
        pts_s = " ".join(
            f"{x0 + pad_x + (float(xv) / max_x) * us_w:.1f},"
            f"{y0 + pad_top + (1.0 - float(yv) / max_h) * us_h:.1f}"
            for xv, yv in zip(ic, dc, strict=True)
        )
        parts.append(
            f'<polyline points="{pts_s}" fill="none" stroke="#334155" '
            'stroke-width="1.15" stroke-opacity="0.82"/>'
        )
    return _close_svg(parts)


def _condensed_size_color(frac: float) -> str:
    """Map normalized cluster size in [0, 1] onto a perceptual teal-to-amber-to-crimson ramp."""
    stops = (
        (148, 163, 184),
        (45, 168, 154),
        (245, 158, 11),
        (220, 38, 38),
    )
    t = max(0.0, min(1.0, frac)) * (len(stops) - 1)
    idx = min(len(stops) - 2, int(t))
    f = t - idx
    a, b = stops[idx], stops[idx + 1]
    r = round(a[0] + (b[0] - a[0]) * f)
    g = round(a[1] + (b[1] - a[1]) * f)
    bl = round(a[2] + (b[2] - a[2]) * f)
    return f"rgb({r},{g},{bl})"


def _draw_condensed_panel(
    parts: list[str],
    tree: CondensedTree,
    rect: _Rect,
    selected: tuple[int, ...] = (),
) -> None:
    """Draw an HDBSCAN condensed-tree icicle/ribbon plot with optional selection ovals."""
    _panel_bg(parts, rect)
    layout = tree.to_layout()
    x0, y0, w, hh = rect
    pad_l, pad_r, pad_t, pad_b = 44.0, 22.0, 20.0, 20.0
    us_w = max(w - pad_l - pad_r, 10.0)
    us_h = max(hh - pad_t - pad_b, 10.0)
    max_lam = max(layout.max_lambda, 1e-12)
    max_sz = max(int(np.max(layout.sizes)), 1)
    max_half_w = min(22.0, 0.36 * us_w / max(len(tree.nodes), 1) + 9.0)

    def _mx(xv: float) -> float:
        return x0 + pad_l + xv * us_w

    def _my(lv: float) -> float:
        return y0 + pad_t + min(1.0, lv / max_lam) * us_h

    # Left vertical lambda axis
    ax_x = x0 + pad_l - 8.0
    _line(parts, ax_x, y0 + pad_t, ax_x, y0 + pad_t + us_h, 'stroke="#94a3b8" stroke-width="1"')
    for frac in (0.0, 0.5, 1.0):
        lv = frac * max_lam
        py = _my(lv)
        _line(parts, ax_x - 3.0, py, ax_x, py, 'stroke="#94a3b8" stroke-width="1"')
        _text(parts, ax_x - 6.0, py + 3.0, f"{lv:.2g}", "mt-sub", ' text-anchor="end"')
    _text(parts, x0 + 10.0, y0 + 13.0, "λ = 1/d ↓", "mt-sub")

    for xl, xr, slam in layout.split_bars:
        py = _my(float(slam))
        _line(parts, _mx(float(xl)), py, _mx(float(xr)), py, 'stroke="#475569" stroke-width="1.4"')

    sel_map = {cid: idx for idx, cid in enumerate(selected)}
    for cid, prof in enumerate(layout.profiles):
        cx = _mx(float(layout.x_centers[cid]))
        left_pts = [
            f"{cx - max(1.6, (float(sz) / max_sz) * max_half_w):.1f},{_my(float(lv)):.1f}"
            for lv, sz in prof
        ]
        right_pts = [
            f"{cx + max(1.6, (float(sz) / max_sz) * max_half_w):.1f},{_my(float(lv)):.1f}"
            for lv, sz in reversed(prof)
        ]
        col = _condensed_size_color(float(layout.sizes[cid]) / max_sz)
        poly = " ".join(left_pts + right_pts)
        parts.append(
            f'<polygon points="{poly}" fill="{col}" fill-opacity="0.82" '
            'stroke="#ffffff" stroke-width="0.6"/>'
        )
        if cid in sel_map:
            y_top = _my(float(layout.birth_lambdas[cid]))
            y_bot = _my(float(layout.death_lambdas[cid]))
            ry = max(8.0, 0.5 * (y_bot - y_top) + 4.0)
            rx = max(10.0, (float(layout.sizes[cid]) / max_sz) * max_half_w + 5.0)
            ring = _axis_color(sel_map[cid])
            parts.append(
                f'<ellipse cx="{cx:.1f}" cy="{0.5 * (y_top + y_bot):.1f}" '
                f'rx="{rx:.1f}" ry="{ry:.1f}" fill="none" stroke="{ring}" '
                'stroke-width="2.0"/>'
            )


def _render_condensed_tree_svg(tree: CondensedTree, opts: _SvgOpts) -> str:
    header = f"CondensedTree (min_cluster_size={tree.min_cluster_size})"
    sub = f"n={tree.n_points:,} · condensed_clusters={len(tree.nodes)}"
    if not tree.nodes:
        return _render_empty_svg(header, f"empty condensed tree ({sub})", opts.width)
    parts, body = _open_card(opts, header, sub)
    _draw_condensed_panel(parts, tree, body)
    return _close_svg(parts)


def _render_cluster_result_svg(res: ClusterResult, opts: _SvgOpts) -> str:
    n_noise = int(np.count_nonzero(res.labels == -1))
    header = "ClusterResult (FOSC / HDBSCAN)"
    sub = (
        f"n={res.condensed.n_points:,} · clusters={res.n_clusters} · "
        f"noise={n_noise} · min_cluster_size={res.condensed.min_cluster_size}"
    )
    if not res.condensed.nodes:
        return _render_empty_svg(header, sub, opts.width)
    parts, body = _open_card(opts, header, sub)
    pts = res.condensed.points
    if pts is not None and pts.shape[0] == res.labels.size and pts.shape[1] == 2:
        left, right = _split_rect(body)
        _panel_bg(parts, left)
        xf = _Transform2D.from_points(left, pts, isotropic=True)
        step = max(1, pts.shape[0] // opts.max_points) if pts.shape[0] > opts.max_points else 1
        for idx in range(0, pts.shape[0], step):
            lbl = int(res.labels[idx])
            col = "#94a3b8" if lbl < 0 else _axis_color(lbl)
            r = 2.0 if lbl < 0 else 2.8
            _circle(parts, *xf.at(pts, idx), r, f'fill="{col}" opacity="0.85"')
        _draw_condensed_panel(parts, res.condensed, right, res.selected_clusters)
    else:
        _draw_condensed_panel(parts, res.condensed, body, res.selected_clusters)
    return _close_svg(parts)


def _draw_density_caps(
    parts: list[str],
    dct: DensityClusterTree,
    level: float,
    mx: Callable[[float], float],
    my: Callable[[float], float],
    y_bot: float,
) -> list[tuple[float, float, str]]:
    """Fill each high-density cap of L_p(level) and draw its base interval segment."""
    intervals = dct.level_set_intervals(level)
    y_lv = my(level)
    colored: list[tuple[float, float, str]] = []
    for idx, (a, b) in enumerate(intervals):
        col = _axis_color(idx)
        colored.append((a, b, col))
        mask = (dct.x > a) & (dct.x < b)
        xs = np.concatenate(([a], dct.x[mask], [b]))
        ps = np.concatenate(([level], dct.density[mask], [level]))
        pts_s = " ".join(
            f"{mx(float(xv)):.1f},{my(float(pv)):.1f}" for xv, pv in zip(xs, ps, strict=True)
        )
        parts.append(f'<polygon points="{pts_s}" fill="{col}" fill-opacity="0.24" stroke="none"/>')
        parts.append(
            f'<polyline points="{pts_s}" fill="none" stroke="{col}" stroke-width="1.9" '
            'stroke-linejoin="round"/>'
        )
        bar_style = f'stroke="{col}" stroke-width="3.2" stroke-linecap="round"'
        _line(parts, mx(a), y_bot + 9.0, mx(b), y_bot + 9.0, bar_style)
        lbl_attrs = f' fill="{col}" font-weight="600"'
        _text(parts, 0.5 * (mx(a) + mx(b)), y_bot + 21.0, f"A{idx + 1}", "mt-lbl", lbl_attrs)
    _line(
        parts,
        mx(float(dct.x[0])),
        y_lv,
        mx(float(dct.x[-1])),
        y_lv,
        'stroke="#2563eb" stroke-width="1.1" stroke-dasharray="4 3" stroke-opacity="0.75"',
    )
    return colored


def _draw_density_panel(
    parts: list[str],
    dct: DensityClusterTree,
    rect: _Rect,
    max_p: float,
    slice_lv: float | None,
) -> list[tuple[float, float, str]]:
    """Draw the 1D density curve p(x), saddle merge levels, and high-density level set."""
    _panel_bg(parts, rect, title="Density p(x) & upper level set L_p(λ₀)")
    x0, y0, w, hh = rect
    pad_l, pad_r, pad_t, pad_b = 34.0, 14.0, 30.0, 28.0
    us_w, us_h = max(w - pad_l - pad_r, 10.0), max(hh - pad_t - pad_b, 10.0)
    y_bot = y0 + pad_t + us_h
    lo_x, hi_x = float(dct.x[0]), float(dct.x[-1])
    span_x = hi_x - lo_x if hi_x > lo_x else 1.0

    def _mx(xv: float) -> float:
        return x0 + pad_l + ((xv - lo_x) / span_x) * us_w

    def _my(pv: float) -> float:
        return y_bot - (pv / max_p) * us_h

    # Clean L-axes
    ax_x = x0 + pad_l
    _line(parts, ax_x, y0 + pad_t, ax_x, y_bot, 'stroke="#94a3b8" stroke-width="1"')
    _line(parts, ax_x, y_bot, x0 + w - pad_r, y_bot, 'stroke="#94a3b8" stroke-width="1"')
    lam_attrs = ' text-anchor="end" font-weight="600"'
    _text(parts, ax_x - 5.0, y0 + pad_t + 6.0, "λ", "mt-sub", lam_attrs)
    _text(parts, ax_x - 5.0, y_bot + 3.0, "0", "mt-sub", ' text-anchor="end"')

    # Base density fill and stroke
    step = max(1, dct.x.size // 220)
    xs_sub, ps_sub = dct.x[::step], dct.density[::step]
    curve = " ".join(
        f"{_mx(float(xv)):.1f},{_my(float(pv)):.1f}" for xv, pv in zip(xs_sub, ps_sub, strict=True)
    )
    poly = f"{_mx(lo_x):.1f},{y_bot:.1f} {curve} {_mx(hi_x):.1f},{y_bot:.1f}"
    parts.append(f'<polygon points="{poly}" fill="#cbd5e1" fill-opacity="0.38"/>')
    parts.append(f'<polyline points="{curve}" fill="none" stroke="#334155" stroke-width="1.6"/>')

    # Saddle merge level lines
    for step_i in range(dct.merges.shape[0]):
        lam, sx = float(dct.merges[step_i, 2]), float(dct.merges[step_i, 3])
        py = _my(lam)
        _line(
            parts,
            ax_x,
            py,
            x0 + w - pad_r,
            py,
            'stroke="#d97706" stroke-width="1.15" stroke-dasharray="3 3" stroke-opacity="0.82"',
        )
        cx = _mx(sx)
        diamond = (
            f"{cx:.1f},{py - 3.6:.1f} {cx + 3.6:.1f},{py:.1f} "
            f"{cx:.1f},{py + 3.6:.1f} {cx - 3.6:.1f},{py:.1f}"
        )
        parts.append(
            f'<polygon points="{diamond}" fill="#f59e0b" stroke="#78350f" stroke-width="0.9"/>'
        )

    colored = (
        _draw_density_caps(parts, dct, slice_lv, _mx, _my, y_bot) if slice_lv is not None else []
    )
    for j in range(dct.mode_x.size):
        mx_v, mh_v = float(dct.mode_x[j]), float(dct.mode_heights[j])
        col = next((c for a, b, c in colored if a <= mx_v <= b), _axis_color(j))
        cx, cy = _mx(mx_v), _my(mh_v)
        _circle(parts, cx, cy, 3.6, f'fill="{col}" stroke="#ffffff" stroke-width="1.3"')
        _text(parts, cx, cy - 6.0, f"m{j + 1}", "mt-lbl", f' fill="{col}" font-weight="600"')
    return colored


def _draw_exact_cluster_tree_panel(
    parts: list[str],
    dct: DensityClusterTree,
    rect: _Rect,
    max_p: float,
    slice_lv: float | None,
    colored: list[tuple[float, float, str]],
) -> None:
    """Draw the exact rooted cluster tree T(p) aligned vertically to the density axis."""
    _panel_bg(parts, rect, title="Exact cluster tree T(p)")
    x0, y0, w, hh = rect
    pad_l, pad_r, pad_t, pad_b = 18.0, 38.0, 30.0, 28.0
    us_w, us_h = max(w - pad_l - pad_r, 10.0), max(hh - pad_t - pad_b, 10.0)
    y_bot = y0 + pad_t + us_h

    def _my(pv: float) -> float:
        return y_bot - (pv / max_p) * us_h

    m = dct.mode_x.size
    n_tot = m + dct.merges.shape[0]
    nx = np.zeros(n_tot, dtype=np.float64)
    ny = np.zeros(n_tot, dtype=np.float64)
    for j in range(m):
        frac = 0.5 if m == 1 else (0.12 + 0.76 * (j / (m - 1)))
        nx[j] = x0 + pad_l + frac * us_w
        ny[j] = float(dct.mode_heights[j])

    mode_col = [
        next((c for a, b, c in colored if a <= float(dct.mode_x[j]) <= b), _axis_color(j))
        for j in range(m)
    ]

    # Horizontal reference line at slice_lv
    if slice_lv is not None:
        sy = _my(slice_lv)
        _line(
            parts,
            x0 + pad_l - 4.0,
            sy,
            x0 + w - pad_r + 2.0,
            sy,
            'stroke="#2563eb" stroke-width="1.1" stroke-dasharray="4 3" stroke-opacity="0.72"',
        )
        sl_attrs = ' fill="#2563eb" font-weight="600"'
        _text(parts, x0 + w - pad_r + 5.0, sy + 3.0, "λ₀", "mt-sub", sl_attrs)

    # Draw merges from highest saddle down to root
    for s in range(dct.merges.shape[0]):
        lo, hi = int(dct.merges[s, 0]), int(dct.merges[s, 1])
        lam = float(dct.merges[s, 2])
        u = m + s
        nx[u] = 0.5 * (nx[lo] + nx[hi])
        ny[u] = lam
        ym = _my(lam)
        _line(
            parts,
            x0 + pad_l - 4.0,
            ym,
            x0 + w - pad_r + 2.0,
            ym,
            'stroke="#d97706" stroke-width="1.0" stroke-dasharray="3 3" stroke-opacity="0.65"',
        )
        _text(
            parts,
            x0 + w - pad_r + 5.0,
            ym + 3.0,
            f"λ*{'₁₂₃₄₅'[s] if s < 5 else s + 1}",
            "mt-sub",
            ' fill="#b45309" font-weight="600"',
        )
        for child in (lo, hi):
            col = mode_col[child] if child < m else "#334155"
            cx_c, cy_c = float(nx[child]), _my(float(ny[child]))
            _line(parts, cx_c, cy_c, cx_c, ym, f'stroke="{col}" stroke-width="2.1"')
        _line(parts, float(nx[lo]), ym, float(nx[hi]), ym, 'stroke="#334155" stroke-width="2.0"')
        _circle(parts, float(nx[u]), ym, 3.0, 'fill="#f59e0b" stroke="#78350f" stroke-width="0.9"')

    # Root trunk down to lambda = 0
    root_id = n_tot - 1
    rx, ry = float(nx[root_id]), _my(float(ny[root_id]))
    _line(parts, rx, ry, rx, y_bot, 'stroke="#334155" stroke-width="2.1"')
    _text(parts, rx, y_bot + 14.0, "root (λ = 0)", "mt-sub", ' text-anchor="middle"')

    # Mode peak markers
    for j in range(m):
        cx, cy = float(nx[j]), _my(float(ny[j]))
        _circle(parts, cx, cy, 3.8, f'fill="{mode_col[j]}" stroke="#ffffff" stroke-width="1.3"')
        m_attrs = f' fill="{mode_col[j]}" font-weight="600"'
        _text(parts, cx, cy - 6.0, f"m{j + 1}", "mt-lbl", m_attrs)


def _render_density_cluster_tree_svg(dct: DensityClusterTree, opts: _SvgOpts) -> str:
    m = dct.mode_x.size
    header = "Density Cluster Tree T(p)"
    sub = f"modes={m} · saddle_merges={dct.merges.shape[0]}"
    if m == 0:
        return _render_empty_svg(header, "empty density", opts.width)
    parts, body = _open_card(opts, header, sub)
    left, right = _split_rect(body, ratio=0.56)
    max_p = max(float(np.max(dct.density)) * 1.16, 1e-9)
    slice_lv = dct.slice_level
    if slice_lv is None and dct.merges.shape[0] > 0:
        hi_merge = float(np.max(dct.merges[:, 2]))
        lo_peak = float(np.min(dct.mode_heights))
        if lo_peak > hi_merge:
            slice_lv = hi_merge + 0.35 * (lo_peak - hi_merge)
    colored = _draw_density_panel(parts, dct, left, max_p, slice_lv)
    _draw_exact_cluster_tree_panel(parts, dct, right, max_p, slice_lv, colored)
    return _close_svg(parts)


_RENDERERS: tuple[tuple[type, Callable[[Any, _SvgOpts], str]], ...] = (
    (KdTree, _render_kdtree_svg),
    (CoverTree, _render_covertree_svg),
    (GreedyTree, _render_greedy_tree_svg),
    (SplitTree, _render_splittree_svg),
    (QuadTree, _render_quadtree_svg),
    (SegmentTree, _render_segment_tree_svg),
    (IntervalTree, _render_interval_tree_svg),
    (BTree, _render_btree_svg),
    (Wspd, _render_wspd_svg),
    (MstResult, _render_mst_svg),
    (ClusterHierarchy, _render_cluster_hierarchy_svg),
    (CondensedTree, _render_condensed_tree_svg),
    (ClusterResult, _render_cluster_result_svg),
    (DensityClusterTree, _render_density_cluster_tree_svg),
    (NNDescent, _render_nn_descent_svg),
    (RadiusGraph, _render_radius_svg),
)


def to_svg(
    obj: Displayable,
    *,
    width: int = 740,
    height: int = 320,
    max_nodes: int = 63,
    max_points: int = 600,
) -> str:
    """Render a spatial tree or graph result as a standalone accessible SVG string.

    This function constructs a self-contained inline SVG illustrating a tree's
    spatial partition and hierarchy, or a planar graph overlay alongside summary
    distributions for minimum spanning trees and radius graphs.

    Args:
        obj: Tree or graph result instance to render.
        width: Output SVG viewport width in pixels.
        height: Output SVG viewport height in pixels.
        max_nodes: Maximum number of breadth-first arena nodes rendered.
        max_points: Maximum number of points plotted in spatial panels.

    Returns:
        Standalone ``<svg>...</svg>`` markup string.
    """
    ensure(width >= 160, f"width must be at least 160, got {width}")
    ensure(height >= 120, f"height must be at least 120, got {height}")
    ensure(max_nodes >= 1, f"max_nodes must be at least 1, got {max_nodes}")
    ensure(max_points >= 1, f"max_points must be at least 1, got {max_points}")
    opts = _SvgOpts(width=width, height=height, max_nodes=max_nodes, max_points=max_points)
    for cls, renderer in _RENDERERS:
        if isinstance(obj, cls):
            return renderer(obj, opts)
    msg = f"unsupported object for SVG rendering: {type(obj).__name__}"
    raise ValueError(msg)


def to_html(
    obj: Displayable,
    *,
    width: int = 740,
    height: int = 320,
    max_nodes: int = 63,
    max_points: int = 600,
) -> str:
    """Render a spatial tree or graph result as an HTML fragment suitable for notebooks.

    This function wraps [to_svg][spatial_trees.display.to_svg] inside a lightweight
    container element compatible with JupyterLab, VS Code notebooks, and static docs.

    Args:
        obj: Tree or graph result instance to render.
        width: Output SVG viewport width in pixels.
        height: Output SVG viewport height in pixels.
        max_nodes: Maximum number of breadth-first arena nodes rendered.
        max_points: Maximum number of points plotted in spatial panels.

    Returns:
        HTML fragment containing the rendered SVG figure.
    """
    svg = to_svg(obj, width=width, height=height, max_nodes=max_nodes, max_points=max_points)
    return f'<div class="spatial-trees-display">{svg}</div>'


def register_ipython_display() -> bool:
    """Register HTML formatters with an active IPython shell when present.

    This function checks whether IPython is already imported and has an active shell,
    registering [to_html][spatial_trees.display.to_html] on its ``text/html`` display
    formatter and performing no action in non-notebook environments.

    Returns:
        ``True`` if formatters were registered with an active shell, ``False`` otherwise.
    """
    ipython = sys.modules.get("IPython")
    shell = getattr(ipython, "get_ipython", lambda: None)()
    formatters = getattr(getattr(shell, "display_formatter", None), "formatters", None)
    html_fmt = formatters.get("text/html") if isinstance(formatters, dict) else None
    if html_fmt is None:
        return False
    for cls, _ in _RENDERERS:
        html_fmt.for_type(cls, to_html)
    return True
