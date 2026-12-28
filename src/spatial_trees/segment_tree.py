"""Contains iterative flat-array segment trees and elementary-interval stabbing indexes."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ._core import _IntervalTree, _SegmentTree
from ._core import union_area_2d as _union_area_2d
from ._core import union_perimeter_2d as _union_perimeter_2d
from .types import (
    BoundaryName,
    Distances,
    Indices,
    Indptr,
    IntervalTreeStructure,
    Points,
    SegmentOpName,
    SegmentTreeStructure,
    as_float_1d,
    as_points,
    validate_choice,
)
from .utility import ensure, validate_finite_interval


def _normalize_slice(slc: slice, length: int) -> tuple[int, int]:
    ensure(slc.step is None or slc.step == 1, "SegmentTree slices require step=1")
    start, stop, _ = slc.indices(length)
    return start, max(start, stop)


def _as_intervals_2d(data: ArrayLike, *, name: str = "intervals") -> Points:
    ivs = as_points(data, name=name, dim=2)
    ensure(bool(np.all(ivs[:, 0] <= ivs[:, 1])), "each interval must satisfy low <= high")
    return ivs


def _as_rectangles_2d(data: ArrayLike) -> Points:
    rects = as_points(data, name="rectangles", dim=4)
    ordered = bool(np.all(rects[:, 0] <= rects[:, 2]) and np.all(rects[:, 1] <= rects[:, 3]))
    ensure(ordered, "each rectangle must satisfy x0 <= x1 and y0 <= y1")
    return rects


def _normalize_ranges(start: int | ArrayLike, end: int | None, n: int) -> tuple[Indices, bool]:
    if end is not None:
        if not isinstance(start, (int, np.integer)):
            msg = f"range start must be an int, got {start!r}"
            raise ValueError(msg)
        s = int(start)
        ensure(0 <= s <= end <= n, f"invalid range [{s}, {end})")
        return np.array([[s, end]], dtype=np.int64), True
    arr = np.ascontiguousarray(np.asarray(start, dtype=np.int64))
    ensure(arr.ndim == 2 and arr.shape[1] == 2, f"ranges must have shape (m, 2), got {arr.shape}")
    return arr, False


def _normalize_probe(x: float | ArrayLike, *, name: str = "x") -> tuple[Distances, bool]:
    if isinstance(x, (int, float, np.number)):
        val = float(x)
        ensure(math.isfinite(val), f"probe {name} must be finite, got {x}")
        return np.array([val], dtype=np.float64), True
    return as_float_1d(x, name=name), False


class SegmentTree:
    """Elementary-interval flat-array segment tree supporting geometric and lazy range queries.

    This class unifies Bentley and Lee's elementary-interval segment tree over known
    sorted endpoints with Al.Cash's iterative power-of-two lazy range engine. It can be
    constructed from a 1D array of values (implicit unit intervals $[i, i+1)$), from an
    explicit endpoint universe via
    [from_endpoints][spatial_trees.segment_tree.SegmentTree.from_endpoints], or directly
    from intervals via
    [from_intervals][spatial_trees.segment_tree.SegmentTree.from_intervals].

    Args:
        values: One-dimensional array-like of finite numeric values.
        op: Associative aggregate operation name.

    See Also:
        [IntervalTree][spatial_trees.segment_tree.IntervalTree],
        [union_area_2d][spatial_trees.segment_tree.union_area_2d],
        [union_perimeter_2d][spatial_trees.segment_tree.union_perimeter_2d]
    """

    def __init__(
        self,
        values: ArrayLike,
        *,
        op: SegmentOpName = "sum",
    ) -> None:
        validate_choice(op, SegmentOpName, "op")
        arr = as_float_1d(values, name="values")
        self._core = _SegmentTree(arr, op=op)

    @classmethod
    def from_endpoints(
        cls,
        endpoints: ArrayLike,
        *,
        op: SegmentOpName = "sum",
    ) -> SegmentTree:
        """Build an elementary-interval segment tree over sorted unique endpoints $E$.

        This factory partitions $[e_0, e_{m-1}]$ into Lee's $2m - 1$ alternating closed
        point singletons $[e_i, e_i]$ (width $0$) and open gaps $(e_i, e_{i+1})$ (width
        $e_{i+1} - e_i$), supporting semi-dynamic interval insertion/deletion, stabbing,
        union measure, connected components, and coordinate-addressed lazy range updates.

        Args:
            endpoints: 1D numeric array-like of finite endpoint coordinates.
            op: Default aggregate operation for range queries.

        Returns:
            Initialized [SegmentTree][spatial_trees.segment_tree.SegmentTree] over $E$.
        """
        validate_choice(op, SegmentOpName, "op")
        eps = as_float_1d(endpoints, name="endpoints")
        inst = cls.__new__(cls)
        inst._core = _SegmentTree.from_endpoints(eps, op=op)
        return inst

    @classmethod
    def from_intervals(
        cls,
        intervals: ArrayLike,
        *,
        closed: BoundaryName = "both",
        weights: ArrayLike | None = None,
        op: SegmentOpName = "sum",
    ) -> SegmentTree:
        """Build an elementary-interval segment tree populated with geometric intervals.

        This factory extracts sorted unique endpoints, constructs the $2m - 1$ elementary
        partition, registers every interval into its $O(\\log m)$ canonical nodes, and
        accumulates per-interval weights (default ``1.0``) into the depth field.

        Args:
            intervals: ``(m, 2)`` numeric array of interval bounds ``[low, high]``.
            closed: Boundary inclusion convention (``"both"``, ``"left"``, ``"right"``,
                or ``"neither"``).
            weights: Optional ``(m,)`` finite per-interval scalar weights (default ``1.0``).
            op: Default aggregate operation for range queries.

        Returns:
            Populated [SegmentTree][spatial_trees.segment_tree.SegmentTree].
        """
        validate_choice(op, SegmentOpName, "op")
        validate_choice(closed, BoundaryName, "closed")
        ivs = _as_intervals_2d(intervals)
        w_arr = (
            None if weights is None else as_float_1d(weights, name="weights", length=ivs.shape[0])
        )
        inst = cls.__new__(cls)
        inst._core = _SegmentTree.from_intervals(ivs, closed=closed, weights=w_arr, op=op)
        return inst

    def __len__(self) -> int:
        """Return the number of elementary leaves (``n`` or ``2m - 1``)."""
        return self._core.n

    def __repr__(self) -> str:
        """Return a concise summary representation of this segment tree."""
        if self._core.has_endpoints:
            return (
                f"SegmentTree(n_leaves={len(self)}, n_endpoints={len(self.endpoints)}, "
                f"n_intervals={self.n_intervals}, op={self.op!r})"
            )
        return f"SegmentTree(n={len(self)}, op={self.op!r})"

    def __getstate__(self) -> tuple[bool, Distances, Distances, Points | None, str]:
        s = self.structure()
        eps = s.endpoints if s.endpoints is not None else np.zeros(0, dtype=np.float64)
        return (self._core.has_endpoints, s.values, eps, s.intervals, self.op)

    def __setstate__(
        self,
        state: tuple[bool, Distances, Distances, Points | None, str],
    ) -> None:
        has_eps, vals, eps, ivs, op = state
        if not has_eps:
            self._core = _SegmentTree(vals, op=op)
            return
        core = _SegmentTree.from_endpoints(eps, op=op)
        if ivs is not None and len(ivs):
            for lo, hi in ivs.tolist():
                core.insert_interval(float(lo), float(hi))
        if len(vals):
            for i, v in enumerate(vals.tolist()):
                if core.query(np.array([[i, i + 1]], dtype=np.int64))[0][0] != v:
                    core.update_point(i, v)
        self._core = core

    @property
    def op(self) -> str:
        """Return the configured associative aggregate operation name."""
        return self._core.op

    @property
    def capacity(self) -> int:
        """Return the internal power-of-two leaf capacity (``0`` when empty)."""
        return self._core.capacity

    @property
    def endpoints(self) -> Distances:
        """Return sorted unique real endpoints (empty for discrete unit-grid trees)."""
        return self._core.endpoints()

    @property
    def n_intervals(self) -> int:
        """Return the number of currently active registered geometric intervals."""
        return self._core.n_intervals

    def __getitem__(self, key: int | slice) -> float:
        """Query a single element ``seg[i]`` or half-open range aggregate ``seg[l:r]``."""
        if isinstance(key, slice):
            start, stop = _normalize_slice(key, len(self))
        else:
            start = key + len(self) if key < 0 else key
            ensure(0 <= start < len(self), f"index {key} out of range", exc=IndexError)
            stop = start + 1
        vals, _ = self._core.query(np.array([[start, stop]], dtype=np.int64))
        return float(vals[0])

    def __setitem__(self, key: int | slice, value: float) -> None:
        """Update a single element ``seg[i] = v`` or assign a range ``seg[l:r] = v``."""
        if isinstance(key, slice):
            start, stop = _normalize_slice(key, len(self))
            self.range_assign(start, stop, value)
            return
        idx = key + len(self) if key < 0 else key
        ensure(0 <= idx < len(self), f"index {key} out of range", exc=IndexError)
        self.update_point(idx, value)

    def query(
        self,
        start: int | ArrayLike,
        end: int | None = None,
    ) -> float | Distances:
        """Evaluate the scalar aggregate over one range ``[start, end)`` or an ``(m, 2)`` batch.

        Args:
            start: Inclusive start index (with ``end`` supplied), or ``(m, 2)`` integer
                array of half-open ``[start, end)`` bounds when ``end is None``.
            end: Exclusive end index for a single range query.

        Returns:
            Aggregated scalar float for a single range, or ``(m,)`` float64 array for a batch.
        """
        arr, single = _normalize_ranges(start, end, len(self))
        vals, _ = self._core.query(arr)
        return float(vals[0]) if single else vals

    def query_arg(
        self,
        start: int | ArrayLike,
        end: int | None = None,
    ) -> tuple[float, int | None] | tuple[Distances, Indices]:
        """Evaluate range aggregates and achieving indices for one range or an ``(m, 2)`` batch.

        Args:
            start: Inclusive start index (with ``end``), or ``(m, 2)`` array of ranges.
            end: Exclusive end index for a single range query.

        Returns:
            ``(value, index)`` for a single range, or ``(values, indices)`` arrays for a batch
            (with ``-1`` where no achieving index applies).
        """
        arr, single = _normalize_ranges(start, end, len(self))
        vals, idxs = self._core.query(arr)
        if single:
            idx_val = int(idxs[0])
            return float(vals[0]), (None if idx_val < 0 else idx_val)
        return vals, idxs

    def update_point(self, index: int, value: float) -> None:
        """Replace the scalar element at ``index`` in $O(\\log n)$ time.

        Args:
            index: Zero-based element index.
            value: Finite replacement value.
        """
        val = float(value)
        ensure(0 <= index < len(self), f"index {index} out of range for length {len(self)}")
        ensure(math.isfinite(val), f"value must be finite, got {value}")
        self._core.update_point(index, val)

    def range_add(self, start: int, end: int, delta: float) -> None:
        """Add ``delta`` to every element in ``[start, end)`` using lazy propagation.

        Args:
            start: Inclusive start index.
            end: Exclusive end index.
            delta: Finite additive offset.
        """
        d = float(delta)
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        ensure(math.isfinite(d), f"delta must be finite, got {delta}")
        self._core.range_add(start, end, d)

    def range_assign(self, start: int, end: int, value: float) -> None:
        """Assign ``value`` to every element in ``[start, end)`` using lazy propagation.

        Args:
            start: Inclusive start index.
            end: Exclusive end index.
            value: Finite scalar value.
        """
        val = float(value)
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        ensure(math.isfinite(val), f"value must be finite, got {value}")
        self._core.range_assign(start, end, val)

    def query_interval(
        self,
        low: float,
        high: float,
        *,
        closed: BoundaryName = "both",
    ) -> float:
        """Evaluate the configured aggregate over an arbitrary real coordinate window.

        For ``op="sum"``, this returns the exact piecewise-constant integral
        $\\int_{\\text{low}}^{\\text{high}} f(x)\\,dx$ including exact gap clipping.

        Args:
            low: Lower coordinate bound.
            high: Upper coordinate bound (must satisfy ``low <= high``).
            closed: Boundary inclusion convention (``"both"``, ``"left"``, ``"right"``,
                or ``"neither"``).

        Returns:
            Aggregated scalar float over the coordinate window.
        """
        validate_choice(closed, BoundaryName, "closed")
        val, _ = self._core.query_coord(float(low), float(high), closed=closed)
        return float(val)

    def range_add_interval(
        self,
        low: float,
        high: float,
        delta: float,
        *,
        closed: BoundaryName = "both",
    ) -> None:
        """Lazily add ``delta`` across an endpoint-aligned coordinate interval.

        Args:
            low: Lower endpoint coordinate (must lie in ``self.endpoints``).
            high: Upper endpoint coordinate (must lie in ``self.endpoints``).
            delta: Finite additive offset.
            closed: Boundary inclusion convention.
        """
        validate_choice(closed, BoundaryName, "closed")
        d = float(delta)
        ensure(math.isfinite(d), f"delta must be finite, got {delta}")
        self._core.range_add_coord(float(low), float(high), d, closed=closed)

    def range_assign_interval(
        self,
        low: float,
        high: float,
        value: float,
        *,
        closed: BoundaryName = "both",
    ) -> None:
        """Lazily assign ``value`` across an endpoint-aligned coordinate interval.

        Args:
            low: Lower endpoint coordinate (must lie in ``self.endpoints``).
            high: Upper endpoint coordinate (must lie in ``self.endpoints``).
            value: Finite replacement scalar value.
            closed: Boundary inclusion convention.
        """
        validate_choice(closed, BoundaryName, "closed")
        val = float(value)
        ensure(math.isfinite(val), f"value must be finite, got {value}")
        self._core.range_assign_coord(float(low), float(high), val, closed=closed)

    def insert(
        self,
        low: float,
        high: float,
        *,
        closed: BoundaryName = "both",
        weight: float = 1.0,
    ) -> int:
        """Semi-dynamically insert an endpoint-aligned interval and return its ID.

        Args:
            low: Lower endpoint coordinate (must lie in ``self.endpoints``).
            high: Upper endpoint coordinate (must lie in ``self.endpoints``).
            closed: Boundary inclusion convention.
            weight: Finite additive weight applied to the depth field (default ``1.0``).

        Returns:
            Zero-based integer interval identifier usable with ``remove``.
        """
        validate_choice(closed, BoundaryName, "closed")
        w = float(weight)
        ensure(math.isfinite(w), f"weight must be finite, got {weight}")
        return self._core.insert_interval(float(low), float(high), closed=closed, weight=w)

    def remove(self, interval_id: int) -> bool:
        """Semi-dynamically delete a previously inserted interval by identifier.

        Args:
            interval_id: Zero-based identifier returned by ``insert`` or assigned by
                ``from_intervals``.

        Returns:
            ``True`` if the interval was active and removed, ``False`` if already removed.
        """
        ensure(interval_id >= 0, f"interval_id must be non-negative, got {interval_id}")
        return self._core.delete_interval(interval_id)

    def stab(self, x: float | ArrayLike) -> Indices | tuple[Indptr, Indices]:
        """Return active interval IDs containing coordinate ``x`` (zero duplicates).

        Args:
            x: Single finite coordinate or 1D array-like of probe coordinates.

        Returns:
            Sorted 1D ``int64`` interval IDs for a scalar probe, or CSR
            ``(indptr, indices)`` for a 1D batch.
        """
        arr, single = _normalize_probe(x, name="x")
        indptr, indices = self._core.stab(arr)
        return indices if single else (indptr, indices)

    def stab_count(self, x: float | ArrayLike) -> float | Distances:
        """Return the stabbing multiplicity at coordinate ``x`` in $O(\\log m)$ time.

        Args:
            x: Single finite coordinate or 1D array-like of probe coordinates.

        Returns:
            Scalar count for a single probe, or ``(q,)`` float64 array for a batch.
        """
        arr, single = _normalize_probe(x, name="x")
        vals = self._core.stab_count(arr)
        return float(vals[0]) if single else vals

    def value_at(self, x: float | ArrayLike) -> float | Distances:
        """Return the scalar field value at coordinate ``x`` in $O(\\log m)$ time.

        Args:
            x: Single finite coordinate or 1D array-like of probe coordinates.

        Returns:
            Scalar value for a single probe, or ``(q,)`` float64 array for a batch.
        """
        arr, single = _normalize_probe(x, name="x")
        vals = self._core.value_at(arr)
        return float(vals[0]) if single else vals

    def measure(self, low: float | None = None, high: float | None = None) -> float:
        """Return the exact Lebesgue measure (covered length where value $> 0$).

        Runs in $O(1)$ time for the full domain (``low=None, high=None``) and $O(\\log N)$
        time for any coordinate sub-window ``[low, high]``.

        Args:
            low: Optional lower coordinate bound of a sub-window.
            high: Optional upper coordinate bound of a sub-window.

        Returns:
            Non-negative total covered length.
        """
        return float(self._core.measure(low, high))

    def n_components(self) -> int:
        """Return the number of disjoint maximal connected components in the covered union."""
        return self._core.n_components()

    def max_depth(
        self,
        low: float | None = None,
        high: float | None = None,
    ) -> tuple[float, float | None]:
        """Return ``(max_value, representative_coord)`` over the domain or ``[low, high]``."""
        return self._core.max_depth(low, high)

    def find_first_ge(self, start: int, end: int, threshold: float) -> int | None:
        """Find the smallest leaf index in ``[start, end)`` with value $\\ge \\text{threshold}$.

        Runs in $O(\\log N)$ time via top-down tree descent.
        """
        thr = float(threshold)
        ensure(not math.isnan(thr), "threshold must not be NaN")
        ensure(0 <= start <= end <= len(self), f"invalid range [{start}, {end})")
        return self._core.find_first_ge(start, end, thr)

    def prefix_lower_bound(self, target: float) -> int | None:
        """Find the smallest leaf index $i$ with weighted prefix sum $\\ge \\text{target}$.

        Runs in $O(\\log N)$ time via top-down tree descent (requires non-negative values).
        """
        t = float(target)
        ensure(math.isfinite(t), f"target must be finite, got {target}")
        return self._core.prefix_lower_bound(t)

    def to_array(self) -> Distances:
        """Materialize all ``n`` current leaf values as a one-dimensional float64 array."""
        return self._core.to_array()

    def structure(self) -> SegmentTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        meta, arrays = self._core.structure()
        return SegmentTreeStructure(*meta, *arrays)


def union_area_2d(rectangles: ArrayLike) -> float:
    """Compute the exact union area of axis-aligned 2D rectangles in $O(n \\log n)$ time.

    This sweep-line solver uses a 1D elementary-interval
    [SegmentTree][spatial_trees.segment_tree.SegmentTree] along the $y$-axis (Klee's
    measure problem) without requiring a multi-level 2D tree.

    Args:
        rectangles: ``(n, 4)`` numeric array of rectangles ``[x0, y0, x1, y1]``.

    Returns:
        Exact non-negative union area.
    """
    return float(_union_area_2d(_as_rectangles_2d(rectangles)))


def union_perimeter_2d(rectangles: ArrayLike) -> float:
    """Compute the exact union perimeter of axis-aligned 2D rectangles in $O(n \\log n)$ time.

    This sweep-line solver uses a 1D elementary-interval
    [SegmentTree][spatial_trees.segment_tree.SegmentTree] tracking both covered measure
    and active connected components along the $y$-axis (Bentley 1977 / Lee Ch. 18).

    Args:
        rectangles: ``(n, 4)`` numeric array of rectangles ``[x0, y0, x1, y1]``.

    Returns:
        Exact non-negative union perimeter.
    """
    return float(_union_perimeter_2d(_as_rectangles_2d(rectangles)))


class IntervalTree:
    """Centered interval tree for 1D stabbing, overlap, and point membership queries.

    This class stores each closed interval $[a_k, b_k]$ once at the highest node whose
    median split coordinate lies inside $[a_k, b_k]$, using strictly $O(m)$ space to
    answer point stabbing, interval overlap, and optional 1D point membership queries
    in $O(\\log m + k)$ time without duplicate hits.

    Args:
        intervals: ``(m, 2)`` numeric array of closed interval endpoints ``[low, high]``.
        points: Optional ``(n,)`` one-dimensional point coordinates indexed for membership queries.

    See Also:
        [SegmentTree][spatial_trees.segment_tree.SegmentTree],
        [BTree][spatial_trees.btree.BTree]
    """

    def __init__(self, intervals: ArrayLike, *, points: ArrayLike | None = None) -> None:
        ivs = _as_intervals_2d(intervals)
        pts = None if points is None else as_float_1d(points, name="points")
        self._core = _IntervalTree(ivs, points=pts)

    def __len__(self) -> int:
        """Return the number of indexed closed intervals."""
        return self._core.n_intervals

    def __repr__(self) -> str:
        """Return a concise summary representation of this interval tree."""
        return f"IntervalTree(n_intervals={self.n_intervals}, n_points={self.n_points})"

    def __getstate__(self) -> tuple[Points, Distances | None]:
        s = self.structure()
        return (s.intervals, s.points if self.n_points > 0 else None)

    def __setstate__(self, state: tuple[Points, Distances | None]) -> None:
        ivs, pts = state
        self._core = _IntervalTree(ivs, points=pts)

    @property
    def n_intervals(self) -> int:
        """Return the number of indexed closed intervals."""
        return self._core.n_intervals

    @property
    def n_points(self) -> int:
        """Return the number of attached 1D points."""
        return self._core.n_points

    @property
    def n_nodes(self) -> int:
        """Return the number of centered split nodes in the interval tree."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the maximum depth of the centered interval tree."""
        return self._core.height

    @property
    def bounds(self) -> tuple[float, float] | None:
        """Return ``(min_endpoint, max_endpoint)`` over indexed intervals, or ``None``."""
        return self._core.bounds

    @property
    def endpoints(self) -> Distances:
        """Return the sorted array of unique interval endpoints."""
        return self._core.endpoints()

    def stab(self, x: float | ArrayLike) -> Indices | tuple[Indptr, Indices]:
        """Return interval indices containing scalar ``x`` or a 1D batch of coordinates.

        Args:
            x: Finite scalar query coordinate or ``(q,)`` array-like of query coordinates.

        Returns:
            Sorted ``int64`` interval indices for scalar ``x``, or CSR ``(indptr, indices)``
            for a 1D batch.
        """
        arr, single = _normalize_probe(x, name="xs")
        indptr, ids = self._core.stab(arr)
        return ids if single else (indptr, ids)

    def query_overlap(self, low: float, high: float) -> Indices:
        """Return sorted indices of all indexed intervals intersecting ``[low, high]``.

        Args:
            low: Lower bound of the closed query interval.
            high: Upper bound of the closed query interval ($\\text{low} \\le \\text{high}$).

        Returns:
            Sorted 1D ``int64`` array of overlapping interval indices.
        """
        lo, hi = validate_finite_interval(low, high, name="query bounds")
        return self._core.query_overlap(lo, hi)

    def query_points(self, low: float, high: float) -> Indices:
        """Return sorted original indices of attached 1D points inside ``[low, high]``.

        Args:
            low: Lower bound of the closed query interval.
            high: Upper bound of the closed query interval.

        Returns:
            Sorted 1D ``int64`` array of point indices in ``[low, high]``.
        """
        lo, hi = validate_finite_interval(low, high, name="query bounds")
        return self._core.query_points(lo, hi)

    def interval_points(self, interval_id: int) -> Indices:
        """Return sorted indices of attached 1D points falling inside interval ``interval_id``.

        Args:
            interval_id: Zero-based index of an indexed interval.

        Returns:
            Sorted 1D ``int64`` array of point indices contained in that interval.
        """
        ensure(
            0 <= interval_id < self.n_intervals,
            f"interval_id {interval_id} out of range for {self.n_intervals} intervals",
        )
        return self._core.interval_points(interval_id)

    def structure(self) -> IntervalTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        n_intervals, arrays = self._core.structure()
        return IntervalTreeStructure(n_intervals, *arrays)
