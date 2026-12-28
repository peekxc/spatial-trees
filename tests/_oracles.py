"""Contains brute-force oracles shared across the spatial_trees test suite."""

from __future__ import annotations

import math

import numpy as np

from spatial_trees import RadiusGraph
from spatial_trees.metrics import MetricSpec, normalize_cover_metric
from spatial_trees.types import Distances, Edges, Indices, Points, Weights


def pairwise(a: Points, b: Points, metric: MetricSpec = "euclidean") -> Points:
    """Return the dense ``(len(a), len(b))`` distance matrix between rows of ``a`` and ``b``."""
    name, p = normalize_cover_metric(metric)
    if name == "cosine":
        na = np.linalg.norm(a, axis=1, keepdims=True)
        nb = np.linalg.norm(b, axis=1, keepdims=True)
        denom = na @ nb.T
        dot = a @ b.T
        safe_denom = np.where(denom > 0.0, denom, 1.0)
        cos = np.where(denom > 0.0, np.clip(dot / safe_denom, -1.0, 1.0), 0.0)
        both_zero = (na == 0.0) & (nb.T == 0.0)
        return np.where(both_zero, 0.0, np.where(denom == 0.0, math.pi / 2.0, np.arccos(cos)))
    diff = np.abs(a[:, None, :] - b[None, :, :])
    if name == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=2))
    if name == "manhattan":
        return np.sum(diff, axis=2)
    if name == "chebyshev":
        return np.max(diff, axis=2)
    order = 2.0 if p is None else p
    return np.power(np.sum(np.power(diff, order), axis=2), 1.0 / order)


def knn_oracle(dmat: Points, k: int) -> tuple[Indices, Distances]:
    """Return the ``k`` nearest column indices and distances per row, ties broken by index."""
    idx = np.argsort(dmat, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(dmat, idx, axis=1)


def kruskal(dmat: Points) -> tuple[Edges, Weights]:
    """Return Kruskal minimum spanning tree edges and weights of a dense distance matrix."""
    n = dmat.shape[0]
    iu, iv = np.triu_indices(n, k=1)
    w = dmat[iu, iv]
    order = np.lexsort((iv, iu, w))
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out_edges: list[tuple[int, int]] = []
    out_weights: list[float] = []
    for idx in order:
        u = int(iu[idx])
        v = int(iv[idx])
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[rv] = ru
            out_edges.append((u, v))
            out_weights.append(float(w[idx]))
    if not out_edges:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float64)
    return np.array(out_edges, dtype=np.int64), np.array(out_weights, dtype=np.float64)


def assert_radius_rows(graph: RadiusGraph, dmat: Points, radius: float, atol: float) -> None:
    """Assert every CSR row lists exactly the columns within ``radius``, sorted by distance."""
    for qi in range(dmat.shape[0]):
        got_idx, got_dist = graph.row(qi)
        exp_idx = np.flatnonzero(dmat[qi] <= radius)
        exp_idx = exp_idx[np.lexsort((exp_idx, dmat[qi, exp_idx]))]
        assert np.array_equal(got_idx, exp_idx)
        assert np.allclose(got_dist, dmat[qi, exp_idx], atol=atol, rtol=0.0)
