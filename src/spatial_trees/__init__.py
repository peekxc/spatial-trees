"""Contains the top-level public API for `spatial_trees`."""

from __future__ import annotations

import importlib.metadata
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .display import to_html, to_svg

try:
    __version__ = importlib.metadata.version("spatial-trees")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0"

from . import data
from ._core import has_parallel
from .btree import (
    BTree,
    SpatialBTree,
    hilbert_decode,
    hilbert_encode,
    morton_decode,
    morton_encode,
)
from .cluster import (
    ClusterHierarchy,
    ClusterResult,
    CondensedNode,
    CondensedTree,
    CondensedTreeLayout,
    DendrogramLayout,
    DensityClusterTree,
    cluster_tree,
    density_cluster_tree,
    eom_stability,
    fosc,
    hdbscan,
    leaf_objective,
    merge_distortion,
    merge_heights,
    rsl,
)
from .covertree import CoverTree
from .dual_tree import dual_kernel_sum, dual_knn, dual_radius_graph
from .greedy_tree import GreedyTree, greedy_permutation
from .kde import kde, nadaraya_watson, scott_cholesky, silverman_cholesky
from .kdtree import KdTree
from .meanshift import MeanShiftResult, mean_shift
from .metrics import Minkowski, MutualReachability
from .mst import mst, prim_mst
from .nn_descent import NNDescent, nn_descent
from .quadtree import (
    Cauchy,
    Gaussian,
    InverseDistance,
    InverseSquare,
    Laplace,
    Logarithmic,
    Matern32,
    QuadTree,
    ScalarCauchy,
)
from .segment_tree import IntervalTree, SegmentTree, union_area_2d, union_perimeter_2d
from .split_tree import SplitTree
from .types import (
    BarnesHutResult,
    BTreeStructure,
    ClosestPairsResult,
    CoverTreeStructure,
    DiameterResult,
    DualKernelResult,
    GreedyPermutation,
    GreedyTreeStructure,
    IntervalTreeStructure,
    KdTreeStructure,
    KnnResult,
    MstResult,
    NNDescentStats,
    NNDescentStructure,
    QuadTreeStructure,
    RadiusGraph,
    SegmentTreeStructure,
    SpannerResult,
    SplitTreeStructure,
    TraversalStats,
)
from .utility import ensure
from .wspd import (
    Wspd,
    approx_diameter,
    approx_mst,
    closest_pair,
    k_closest_pairs,
    t_spanner,
)

if "IPython" in sys.modules:
    from .display import register_ipython_display as _register_ipython_display

    _register_ipython_display()


def __getattr__(name: str) -> object:
    """Lazily expose isolated display helpers without importing rendering code at startup."""
    if name in ("to_html", "to_svg"):
        from . import display

        return getattr(display, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "__version__",
    "BTree",
    "BTreeStructure",
    "BarnesHutResult",
    "Cauchy",
    "ClosestPairsResult",
    "ClusterHierarchy",
    "ClusterResult",
    "CondensedNode",
    "CondensedTree",
    "CondensedTreeLayout",
    "CoverTree",
    "CoverTreeStructure",
    "DendrogramLayout",
    "DensityClusterTree",
    "DiameterResult",
    "DualKernelResult",
    "MeanShiftResult",
    "MstResult",
    "NNDescent",
    "NNDescentStats",
    "NNDescentStructure",
    "Gaussian",
    "GreedyPermutation",
    "GreedyTree",
    "GreedyTreeStructure",
    "IntervalTree",
    "IntervalTreeStructure",
    "InverseDistance",
    "InverseSquare",
    "KdTree",
    "KdTreeStructure",
    "KnnResult",
    "Laplace",
    "Logarithmic",
    "Matern32",
    "Minkowski",
    "MutualReachability",
    "QuadTree",
    "QuadTreeStructure",
    "RadiusGraph",
    "ScalarCauchy",
    "SegmentTree",
    "SegmentTreeStructure",
    "SpannerResult",
    "SpatialBTree",
    "SplitTree",
    "SplitTreeStructure",
    "TraversalStats",
    "Wspd",
    "approx_diameter",
    "approx_mst",
    "closest_pair",
    "cluster_tree",
    "data",
    "density_cluster_tree",
    "dual_kernel_sum",
    "dual_knn",
    "dual_radius_graph",
    "eom_stability",
    "fosc",
    "hdbscan",
    "kde",
    "leaf_objective",
    "mean_shift",
    "merge_distortion",
    "merge_heights",
    "mst",
    "nadaraya_watson",
    "nn_descent",
    "ensure",
    "greedy_permutation",
    "has_parallel",
    "hilbert_decode",
    "hilbert_encode",
    "k_closest_pairs",
    "morton_decode",
    "morton_encode",
    "prim_mst",
    "rsl",
    "scott_cholesky",
    "silverman_cholesky",
    "t_spanner",
    "to_html",
    "to_svg",
    "union_area_2d",
    "union_perimeter_2d",
]
