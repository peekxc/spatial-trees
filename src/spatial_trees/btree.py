"""Contains the cache-conscious arena order-statistic B-tree and space-filling curve keys."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._core import (
    _BTree,
    _SpatialBTree,
    py_hilbert_decode_2d,
    py_hilbert_encode_2d,
    py_morton_decode_2d,
    py_morton_decode_3d,
    py_morton_encode_2d,
    py_morton_encode_3d,
)
from .types import (
    BTreeStructure,
    Distances,
    Indices,
    Indptr,
    Points,
    as_float_1d,
    as_indices,
    as_point_batch,
    as_points,
)
from .utility import ensure, validate_finite_interval


def _normalize_kv_arrays(
    keys: ArrayLike,
    values: ArrayLike | None,
) -> tuple[Distances, Indices | None]:
    k_arr = as_float_1d(np.atleast_1d(keys), name="keys")
    v_arr = None if values is None else as_indices(np.atleast_1d(values), name="values")
    if v_arr is not None:
        ensure(v_arr.shape[0] == k_arr.shape[0], "values length must match keys length")
    return k_arr, v_arr


class BTree:
    """Cache-conscious arena-allocated order-statistic B-tree for 1D numeric keys.

    This class stores sorted ``(key, value)`` pairs in contiguous arena nodes of branching
    order $B = 2t$, supporting $O(n)$ sorted bulk-loading, dynamic insertion and removal,
    and subtree-size augmentation for $O(\\log_B n)$ ``rank``, ``select``, ``predecessor``,
    ``successor``, and range scans.

    Args:
        keys: Optional ``(n,)`` initial finite numeric keys to bulk-load.
        values: Optional ``(n,)`` non-negative integer payloads (defaults to ``0..n - 1``).
        order: Branching order $B \\ge 4$ controlling keys per node (up to $2t - 1$).

    See Also:
        [SpatialBTree][spatial_trees.btree.SpatialBTree],
        [SegmentTree][spatial_trees.segment_tree.SegmentTree]
    """

    def __init__(
        self,
        keys: ArrayLike | None = None,
        values: ArrayLike | None = None,
        *,
        order: int = 16,
    ) -> None:
        ensure(order >= 4, f"BTree order must be at least 4, got {order}")
        if keys is None:
            ensure(values is None, "values cannot be provided without keys")
            self._core = _BTree(None, None, order=order)
            return
        k_arr, v_arr = _normalize_kv_arrays(keys, values)
        self._core = _BTree(k_arr, v_arr, order=order)

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return self._core.n_entries

    def __contains__(self, key: float) -> bool:
        """Return whether ``key`` is currently stored in this B-tree."""
        val = float(key)
        return math.isfinite(val) and self._core.contains(val)

    def __repr__(self) -> str:
        """Return a concise summary representation of this B-tree."""
        return (
            f"BTree(n_entries={len(self)}, order={self.order}, "
            f"n_nodes={self.n_nodes}, height={self.height})"
        )

    def __getstate__(self) -> tuple[Distances, Indices, int]:
        keys, values = self.entries()
        return (keys, values, self.order)

    def __setstate__(self, state: tuple[Distances, Indices, int]) -> None:
        keys, values, order = state
        k_arg = keys if len(keys) else None
        v_arg = values if len(keys) else None
        self._core = _BTree(k_arg, v_arg, order=order)

    @property
    def n_entries(self) -> int:
        """Return the number of stored entries."""
        return self._core.n_entries

    @property
    def order(self) -> int:
        """Return the realized branching factor $B = 2t$."""
        return self._core.order

    @property
    def n_nodes(self) -> int:
        """Return the number of active nodes in the arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the height of the B-tree (0 when empty or a single leaf)."""
        return self._core.height

    @property
    def bounds(self) -> tuple[float, float] | None:
        """Return ``(min_key, max_key)`` in $O(\\log_B n)$ time, or ``None`` when empty."""
        return self._core.bounds

    def __getitem__(
        self,
        key: int | slice,
    ) -> tuple[float, int] | tuple[Distances, Indices]:
        """Select the ``key``-th smallest entry or return ``(keys, values)`` for a rank slice."""
        n = len(self)
        if isinstance(key, slice):
            ensure(key.step is None or key.step == 1, "BTree slices require step=1")
            start, stop, _ = key.indices(n)
            return self._core.slice(start, max(start, stop))
        idx = key + n if key < 0 else key
        ensure(0 <= idx < n, f"index {key} out of range", exc=IndexError)
        return self._core.select(idx)

    def insert(
        self,
        keys: float | ArrayLike,
        values: int | ArrayLike | None = None,
    ) -> None:
        """Insert one ``(key, value)`` pair or a 1D batch into the B-tree.

        Args:
            keys: Single finite numeric sort key or ``(m,)`` array-like of keys.
            values: Optional scalar payload (default ``0``) or ``(m,)`` non-negative
                integer payloads matching ``keys``.
        """
        k_arr, v_arr = _normalize_kv_arrays(keys, values)
        self._core.insert(k_arr, v_arr)

    def remove(
        self,
        keys: float | ArrayLike,
        values: int | ArrayLike | None = None,
    ) -> bool | NDArray[np.bool_]:
        """Remove one matching entry or a 1D batch of targets from the B-tree.

        Args:
            keys: Single finite numeric key or ``(m,)`` array-like of keys to remove.
            values: Optional scalar or ``(m,)`` payload identifiers disambiguating duplicates.

        Returns:
            ``bool`` for a single key, or ``(m,)`` boolean array for a 1D batch.
        """
        k_arr, v_arr = _normalize_kv_arrays(keys, values)
        mask = self._core.remove(k_arr, v_arr)
        return bool(mask[0]) if np.ndim(keys) == 0 else mask

    def count_range(self, low: float, high: float) -> int:
        """Count stored entries satisfying ``low <= key <= high`` in $O(\\log_B n)$ time.

        This method uses subtree-size augmentation without scanning leaf entries.

        Args:
            low: Inclusive lower key bound.
            high: Inclusive upper key bound.

        Returns:
            Number of stored entries inside ``[low, high]``.
        """
        lo, hi = validate_finite_interval(low, high)
        return self._core.count_range(lo, hi)

    def rank(self, key: float) -> int:
        """Return the number of stored entries strictly less than ``key``.

        Args:
            key: Finite numeric query key.

        Returns:
            Zero-based order rank in ``0..=len(self)``.
        """
        k = float(key)
        ensure(math.isfinite(k), f"key must be finite, got {key}")
        return self._core.rank(k)

    def select(self, index: int) -> tuple[float, int]:
        """Return the ``index``-th smallest ``(key, value)`` pair in $O(\\log_B n)$ time.

        Args:
            index: Zero-based order statistic index ($0 \\le \\text{index} < n$).

        Returns:
            Tuple ``(key, value)`` at rank ``index``.
        """
        ensure(0 <= index < len(self), f"index {index} out of range", exc=IndexError)
        return self._core.select(index)

    def predecessor(self, key: float) -> tuple[float, int] | None:
        """Return the largest stored entry strictly less than ``key``, or ``None``.

        Args:
            key: Finite numeric query key.

        Returns:
            ``(key, value)`` tuple or ``None`` if no smaller key exists.
        """
        k = float(key)
        ensure(math.isfinite(k), f"key must be finite, got {key}")
        return self._core.predecessor(k)

    def successor(self, key: float) -> tuple[float, int] | None:
        """Return the smallest stored entry strictly greater than ``key``, or ``None``.

        Args:
            key: Finite numeric query key.

        Returns:
            ``(key, value)`` tuple or ``None`` if no larger key exists.
        """
        k = float(key)
        ensure(math.isfinite(k), f"key must be finite, got {key}")
        return self._core.successor(k)

    def range_scan(
        self,
        low: float | ArrayLike,
        high: float | ArrayLike,
    ) -> tuple[Distances, Indices] | tuple[Indptr, Distances, Indices]:
        """Return entries with ``low <= key <= high`` for one window or a 1D batch.

        Args:
            low: Inclusive scalar lower bound or ``(m,)`` array of lower bounds.
            high: Inclusive scalar upper bound or ``(m,)`` array of upper bounds.

        Returns:
            ``(keys, values)`` for scalar bounds, or CSR ``(indptr, keys, values)`` for 1D arrays.
        """
        if isinstance(low, (int, float, np.number)) and isinstance(high, (int, float, np.number)):
            lo, hi = validate_finite_interval(float(low), float(high))
            _, ks, vs = self._core.range_scan(
                np.array([lo], dtype=np.float64), np.array([hi], dtype=np.float64)
            )
            return ks, vs
        lo_arr = as_float_1d(low, name="low")
        hi_arr = as_float_1d(high, name="high", length=lo_arr.shape[0])
        ensure(bool(np.all(lo_arr <= hi_arr)), "every range must satisfy low <= high")
        return self._core.range_scan(lo_arr, hi_arr)

    def entries(self) -> tuple[Distances, Indices]:
        """Return all stored ``(keys, values)`` arrays in sorted key order."""
        return self._core.entries()

    def verify_invariants(self) -> None:
        """Verify sorted order, node occupancy bounds, uniform leaf depth, and subtree sizes."""
        self._core.verify_invariants()

    def structure(self) -> BTreeStructure:
        """Export a read-only structural snapshot for inspection and visualization."""
        meta, arrays = self._core.structure()
        return BTreeStructure(*meta, *arrays)


def morton_encode(coords: ArrayLike) -> NDArray[np.uint64]:
    """Encode 2D or 3D unsigned integer grid coordinates into Morton (Z-order) keys.

    This function interleaves bits across coordinates (32 bits per axis in 2D, 21 bits per
    axis in 3D) to produce locality-preserving 64-bit unsigned integer keys.

    Args:
        coords: ``(n, 2)`` or ``(n, 3)`` non-negative integer grid coordinates.

    Returns:
        ``(n,)`` ``uint64`` array of Morton codes.
    """
    arr = np.asarray(coords)
    shape_ok = arr.ndim == 2 and arr.shape[1] in (2, 3)
    ensure(shape_ok, f"coords must have shape (n, 2) or (n, 3), got {arr.shape}")
    ensure(np.issubdtype(arr.dtype, np.integer), "coords must have an integer dtype")
    ensure(bool(np.all(arr >= 0)), "coords must be non-negative")
    if arr.shape[1] == 2:
        limit, encode = 0xFFFF_FFFF, py_morton_encode_2d
        msg = "2D Morton coordinates must fit in uint32"
    else:
        limit, encode = 0x001F_FFFF, py_morton_encode_3d
        msg = "3D Morton coordinates must fit in 21-bit unsigned integers"
    ensure(bool(np.all(arr <= limit)), msg)
    return encode(*np.ascontiguousarray(arr.T, dtype=np.uint32))


def morton_decode(codes: ArrayLike, *, dim: int = 2) -> NDArray[np.uint32]:
    """Decode 64-bit Morton (Z-order) keys back into 2D or 3D unsigned integer coordinates.

    Args:
        codes: ``(n,)`` array of ``uint64`` Morton codes.
        dim: Coordinate dimensionality (``2`` or ``3``).

    Returns:
        ``(n, dim)`` ``uint32`` coordinate array.
    """
    ensure(dim in (2, 3), f"dim must be 2 or 3, got {dim}")
    arr = np.ascontiguousarray(np.asarray(codes, dtype=np.uint64))
    ensure(arr.ndim == 1, f"codes must be 1D, got {arr.ndim}D")
    decode = py_morton_decode_2d if dim == 2 else py_morton_decode_3d
    return np.column_stack(decode(arr))


def hilbert_encode(coords: ArrayLike, *, bits: int = 16) -> NDArray[np.uint64]:
    """Encode 2D unsigned integer grid coordinates onto a planar Hilbert space-filling curve.

    Args:
        coords: ``(n, 2)`` integer coordinates in ``[0, 2**bits)``.
        bits: Resolution per axis in ``1..=31``.

    Returns:
        ``(n,)`` ``uint64`` array of Hilbert curve positions.
    """
    ensure(1 <= bits <= 31, f"bits must be in 1..=31, got {bits}")
    arr = np.asarray(coords)
    ensure(arr.ndim == 2 and arr.shape[1] == 2, f"coords must have shape (n, 2), got {arr.shape}")
    ensure(np.issubdtype(arr.dtype, np.integer), "coords must have an integer dtype")
    limit = 1 << bits
    in_bounds = bool(np.all((arr >= 0) & (arr < limit)))
    ensure(in_bounds, f"coords must lie in [0, {limit}) for bits={bits}")
    u = np.ascontiguousarray(arr.T, dtype=np.uint32)
    return py_hilbert_encode_2d(u[0], u[1], bits)


def hilbert_decode(codes: ArrayLike, *, bits: int = 16) -> NDArray[np.uint32]:
    """Decode planar Hilbert curve positions back into 2D unsigned integer grid coordinates.

    Args:
        codes: ``(n,)`` ``uint64`` Hilbert curve positions in ``[0, 4**bits)``.
        bits: Resolution per axis in ``1..=31``.

    Returns:
        ``(n, 2)`` ``uint32`` coordinate array.
    """
    ensure(1 <= bits <= 31, f"bits must be in 1..=31, got {bits}")
    arr = np.ascontiguousarray(np.asarray(codes, dtype=np.uint64))
    ensure(arr.ndim == 1, f"codes must be 1D, got {arr.ndim}D")
    xs, ys = py_hilbert_decode_2d(arr, bits)
    return np.column_stack((xs, ys))


class SpatialBTree:
    """Dynamic 2D spatial index backed by a Morton-keyed arena B-tree.

    This class maps planar coordinates onto 64-bit Morton (Z-order) keys inside an arena
    B-tree, supporting streaming point insertion, point deletion, and exact axis-aligned
    box range queries via Morton sub-box interval decomposition.

    Args:
        points: ``(n, 2)`` initial planar point coordinates.
        bounds: Optional ``(min_x, min_y, max_x, max_y)`` quantization domain bounds.
        order: Underlying B-tree branching order $B \\ge 4$.

    See Also:
        [BTree][spatial_trees.btree.BTree], [QuadTree][spatial_trees.quadtree.QuadTree]
    """

    def __init__(
        self,
        points: ArrayLike,
        *,
        bounds: tuple[float, float, float, float] | None = None,
        order: int = 16,
    ) -> None:
        pts = as_points(points, name="points", dim=2)
        ensure(order >= 4, f"order must be at least 4, got {order}")
        if bounds is not None:
            x0, y0, x1, y1 = (float(v) for v in bounds)
            finite = all(math.isfinite(v) for v in (x0, y0, x1, y1))
            ensure(finite and x0 <= x1 and y0 <= y1, f"invalid domain bounds {bounds}")
            bounds = (x0, y0, x1, y1)
        self._core = _SpatialBTree(pts, bounds=bounds, order=order)

    def __len__(self) -> int:
        """Return the number of active planar points stored in the index."""
        return self._core.n_points

    def __repr__(self) -> str:
        """Return a concise summary representation of this spatial B-tree."""
        return f"SpatialBTree(n_points={len(self)}, order={self.order})"

    def __getstate__(self) -> tuple[Indices, Points, tuple[float, float, float, float], int]:
        ids, pts = self.active_points()
        return (ids, pts, self.bounds, self.order)

    def __setstate__(
        self,
        state: tuple[Indices, Points, tuple[float, float, float, float], int],
    ) -> None:
        ids, pts, bounds, order = state
        if len(ids) == 0 or int(ids[-1]) == len(ids) - 1:
            self._core = _SpatialBTree(pts, bounds=bounds, order=order)
            return
        max_id = int(ids[-1])
        dense = np.zeros((max_id + 1, 2), dtype=np.float64)
        dense[ids] = pts
        core = _SpatialBTree(dense, bounds=bounds, order=order)
        mask = np.ones(max_id + 1, dtype=np.bool_)
        mask[ids] = False
        dead = np.flatnonzero(mask).astype(np.int64)
        if len(dead):
            core.remove(dead)
        self._core = core

    @property
    def n_points(self) -> int:
        """Return the number of active planar points stored in the index."""
        return self._core.n_points

    @property
    def dim(self) -> int:
        """Return the spatial dimensionality (always ``2``)."""
        return 2

    @property
    def order(self) -> int:
        """Return the underlying B-tree branching order."""
        return self._core.order

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return the ``(min_x, min_y, max_x, max_y)`` quantization domain."""
        return self._core.bounds

    @property
    def n_nodes(self) -> int:
        """Return the number of active nodes in the backing B-tree arena."""
        return self._core.n_nodes

    @property
    def height(self) -> int:
        """Return the height of the backing B-tree."""
        return self._core.height

    def active_points(self) -> tuple[Indices, Points]:
        """Return ``(point_ids, points)`` for all active points in ascending ID order."""
        return self._core.active_points()

    def insert(self, points: ArrayLike) -> int | Indices:
        """Insert one 2D point ``(2,)`` or a batch ``(m, 2)`` and return assigned IDs.

        Args:
            points: Single ``(2,)`` planar coordinate vector or ``(m, 2)`` coordinate array.

        Returns:
            Zero-based integer ID for a single point, or ``(m,)`` ``int64`` IDs for a batch.
        """
        pts, single = as_point_batch(points, dim=2)
        ids = self._core.insert(pts)
        return int(ids[0]) if single else ids

    def remove(self, point_ids: int | ArrayLike) -> bool | NDArray[np.bool_]:
        """Remove one active point ID or a 1D batch of point identifiers.

        Args:
            point_ids: Single zero-based point ID or ``(m,)`` non-negative ID array.

        Returns:
            ``bool`` for a single ID, or ``(m,)`` boolean removal mask for a 1D batch.
        """
        mask = self._core.remove(as_indices(np.atleast_1d(point_ids), name="point_ids"))
        return bool(mask[0]) if np.ndim(point_ids) == 0 else mask

    def query_box(
        self,
        low: ArrayLike,
        high: ArrayLike,
    ) -> Indices | tuple[Indptr, Indices]:
        """Return active point IDs inside one rectangle ``(2,)`` or a batch ``(m, 2)``.

        Args:
            low: ``(2,)`` lower-left corner or ``(m, 2)`` lower-left corners.
            high: ``(2,)`` upper-right corner or ``(m, 2)`` upper-right corners.

        Returns:
            Sorted ``int64`` point IDs for a single box, or CSR ``(indptr, indices)`` for a batch.
        """
        lo, single = as_point_batch(low, dim=2, name="low")
        hi, hi_single = as_point_batch(high, dim=2, name="high")
        same = lo.shape == hi.shape and single == hi_single
        ensure(same, "low and high must both have matching shape (2,) or (m, 2)")
        ensure(bool(np.all(lo <= hi)), "every box must satisfy low <= high along both axes")
        indptr, ids = self._core.query_box(lo, hi)
        return ids if single else (indptr, ids)
