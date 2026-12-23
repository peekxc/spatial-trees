"""Contains shared validation utilities for spatial_trees."""

from __future__ import annotations

import math


def ensure(
    condition: bool,
    message: str,
    *,
    exc: type[Exception] = ValueError,
) -> None:
    """Raise ``exc(message)`` when ``condition`` is false.

    This helper centralizes precondition checks so callers validate invariants
    without multi-line branches.

    Args:
        condition: Boolean invariant that must hold.
        message: Error message passed to ``exc`` on failure.
        exc: Exception class raised when ``condition`` is false.
    """
    if not condition:
        raise exc(message)


def infer_condensed_size(length: int) -> int:
    """Infer point count ``n`` from a condensed upper-triangular distance vector length.

    Args:
        length: Number of stored pairwise entries ($n(n - 1) / 2$).

    Returns:
        Non-negative integer vertex count ``n``.
    """
    if length == 0:
        return 0
    disc = 1 + 8 * length
    root = math.isqrt(disc)
    valid = root * root == disc and (1 + root) % 2 == 0
    ensure(valid, f"condensed distance vector length {length} is not a valid n*(n-1)/2")
    return (1 + root) // 2


_VALID_LAYOUTS = frozenset({"dfs", "bfs", "veb"})
_VALID_TRAVERSALS = frozenset({"dfs", "best_first", "bfs"})


def validate_radius(radius: float, *, name: str = "radius") -> float:
    """Validate and return a non-negative, non-NaN search radius (may be ``math.inf``)."""
    r = float(radius)
    msg = f"{name} must be non-negative and non-NaN, got {radius}"
    ensure((not math.isnan(r)) and r >= 0.0, msg)
    return r


def validate_nonneg_finite(value: float, name: str) -> float:
    """Validate and return a finite non-negative float."""
    val = float(value)
    ensure(math.isfinite(val) and val >= 0.0, f"{name} must be finite and >= 0, got {value}")
    return val


def validate_positive_finite(value: float, name: str) -> float:
    """Validate and return a finite strictly positive float."""
    val = float(value)
    ensure(math.isfinite(val) and val > 0.0, f"{name} must be finite and > 0, got {value}")
    return val


def validate_layout(layout: str) -> None:
    """Validate that ``layout`` is one of ``'dfs'``, ``'bfs'``, or ``'veb'``."""
    ensure(layout in _VALID_LAYOUTS, f"layout must be 'dfs', 'bfs', or 'veb', got {layout!r}")


def validate_traversal(traversal: str) -> None:
    """Validate that ``traversal`` is one of ``'dfs'``, ``'best_first'``, or ``'bfs'``."""
    msg = f"traversal must be 'dfs', 'best_first', or 'bfs', got {traversal!r}"
    ensure(traversal in _VALID_TRAVERSALS, msg)


def validate_finite_interval(
    low: float,
    high: float,
    *,
    name: str = "range bounds",
) -> tuple[float, float]:
    """Validate and return finite ordered scalar bounds ``(low, high)`` with ``low <= high``."""
    lo, hi = float(low), float(high)
    ensure(math.isfinite(lo) and math.isfinite(hi), f"{name} must be finite")
    ensure(lo <= hi, f"low {low} must be <= high {high}")
    return lo, hi
