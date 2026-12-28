"""Type stubs for the compiled Rust extension `spatial_trees._core`."""

import numpy as np
from numpy.typing import NDArray

type KdMetaTuple = tuple[int, int, int, int]
type KdArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type KdStructureTuple = tuple[KdMetaTuple, KdArrayTuple]

type CoverMetaTuple = tuple[int, int, int, float]
type CoverArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
]
type CoverStructureTuple = tuple[CoverMetaTuple, CoverArrayTuple]

type QuadMetaTuple = tuple[int, int, int]
type QuadArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type QuadStructureTuple = tuple[QuadMetaTuple, QuadArrayTuple]
type BhStats = tuple[int, int]
type BhConfig = tuple[str, int, float, float]

type SegStructureTuple = tuple[
    tuple[int, int, str],
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ],
]
type IntervalStructureTuple = tuple[
    int,
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.float64],
    ],
]
type BTreeStructureTuple = tuple[
    tuple[int, int, int, int],
    tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
    ],
]

type GreedyMetaTuple = tuple[int, int, int, int]
type GreedyArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type GreedyStructureTuple = tuple[GreedyMetaTuple, GreedyArrayTuple]
type SplitMetaTuple = tuple[int, int, int, int]
type SplitArrayTuple = tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]
type SplitStructureTuple = tuple[SplitMetaTuple, SplitArrayTuple]

type StatsTuple = tuple[int, int, int, int]
type ConfigTuple = tuple[str, bool, float, bool]

class _KdTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
        leaf_size: int = 16,
        split_rule: str = "sliding_midpoint",
        copy_data: bool = True,
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def leaf_size(self) -> int: ...
    @property
    def metric(self) -> str: ...
    @property
    def split_rule(self) -> str: ...
    @property
    def layout(self) -> str: ...
    @property
    def copy_data(self) -> bool: ...
    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...
    def points(self) -> NDArray[np.float64]: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 1,
        eps: float = 0.0,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def count_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> NDArray[np.int64]: ...
    def radius_means(
        self,
        queries: NDArray[np.float64],
        radius: float,
        kernel: str = "uniform",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def radius_kernel_sum(
        self,
        queries: NDArray[np.float64],
        radius: float,
        kernel: str = "uniform",
        weights: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]: ...
    def query_box(
        self,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
    ) -> NDArray[np.int64]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def compact(self, layout: str = "veb") -> None: ...
    def structure(self) -> KdStructureTuple: ...

class _CoverTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
        base: float = 1.3,
    ) -> None: ...
    @staticmethod
    def from_square(
        matrix: NDArray[np.float64],
        base: float = 1.3,
    ) -> _CoverTree: ...
    @staticmethod
    def from_condensed(
        n_points: int,
        condensed: NDArray[np.float64],
        base: float = 1.3,
    ) -> _CoverTree: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def n_arena_nodes(self) -> int: ...
    @property
    def base(self) -> float: ...
    @property
    def metric(self) -> str: ...
    @property
    def layout(self) -> str: ...
    @property
    def height(self) -> int: ...
    @property
    def root_radius(self) -> float: ...
    @property
    def level_range(self) -> tuple[int, int] | None: ...
    def level_counts(self) -> list[tuple[int, int]]: ...
    def points(self) -> NDArray[np.float64]: ...
    def condensed_distances(self) -> NDArray[np.float64] | None: ...
    def net_at_level(self, level: int) -> NDArray[np.int64]: ...
    def net_at_radius(self, radius: float) -> NDArray[np.int64]: ...
    def insert(self, points: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def remove(self, indices: NDArray[np.int64]) -> None: ...
    def compact(self, layout: str = "veb") -> None: ...
    def verify_invariants(self) -> None: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 1,
        eps: float = 0.0,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def count_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> NDArray[np.int64]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def structure(self) -> CoverStructureTuple: ...

class _QuadTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
        leaf_size: int = 8,
        max_depth: int = 32,
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def leaf_size(self) -> int: ...
    @property
    def max_depth(self) -> int: ...
    @property
    def metric(self) -> str: ...
    @property
    def bounds(self) -> tuple[float, float, float, float] | None: ...
    def points(self) -> NDArray[np.float64]: ...
    def weights(self) -> NDArray[np.float64]: ...
    def query_box(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> NDArray[np.int64]: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 1,
        eps: float = 0.0,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def count_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> NDArray[np.int64]: ...
    def barnes_hut_vector(
        self,
        targets: NDArray[np.float64],
        sources: NDArray[np.float64],
        config: BhConfig,
        self_ids: NDArray[np.int64] | None,
    ) -> tuple[NDArray[np.float64], BhStats]: ...
    def barnes_hut_scalar(
        self,
        targets: NDArray[np.float64],
        sources: NDArray[np.float64],
        config: BhConfig,
        self_ids: NDArray[np.int64] | None,
    ) -> tuple[NDArray[np.float64], BhStats]: ...
    def structure(self) -> QuadStructureTuple: ...

type _CoreTree = _KdTree | _CoverTree | _QuadTree | _GreedyTree | _SplitTree

def dual_tree_knn(
    query_tree: _CoreTree,
    ref_tree: _CoreTree,
    k: int,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_tree_radius(
    query_tree: _CoreTree,
    ref_tree: _CoreTree,
    radius: float,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_tree_mst(
    tree: _CoreTree,
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def dual_tree_mutual_reachability_mst(
    tree: _CoreTree,
    core_distances: NDArray[np.float64],
    config: ConfigTuple,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...

type DualKernelStatsTuple = tuple[int, int, int, StatsTuple]
type DualKernelTravTuple = tuple[str, bool, bool, int]

def dual_quadtree_kernel_sum_vector(
    query_tree: _QuadTree,
    ref_tree: _QuadTree,
    sources: NDArray[np.float64],
    kernel_cfg: BhConfig,
    trav_cfg: DualKernelTravTuple,
) -> tuple[NDArray[np.float64], DualKernelStatsTuple]: ...
def dual_quadtree_kernel_sum_scalar(
    query_tree: _QuadTree,
    ref_tree: _QuadTree,
    sources: NDArray[np.float64],
    kernel_cfg: BhConfig,
    trav_cfg: DualKernelTravTuple,
) -> tuple[NDArray[np.float64], DualKernelStatsTuple]: ...

class _GreedyTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
        start: int = 0,
        layout: str = "dfs",
        method: str = "auto",
        approx: float = 1.0,
    ) -> None: ...
    @staticmethod
    def from_square(
        matrix: NDArray[np.float64],
        start: int = 0,
        layout: str = "dfs",
        method: str = "auto",
        approx: float = 1.0,
    ) -> _GreedyTree: ...
    @staticmethod
    def from_condensed(
        n_points: int,
        condensed: NDArray[np.float64],
        start: int = 0,
        layout: str = "dfs",
        method: str = "auto",
        approx: float = 1.0,
    ) -> _GreedyTree: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def metric(self) -> str: ...
    @property
    def layout(self) -> str: ...
    @property
    def approx(self) -> float: ...
    @property
    def root_radius(self) -> float: ...
    def points(self) -> NDArray[np.float64]: ...
    def condensed_distances(self) -> NDArray[np.float64] | None: ...
    def compact(self, layout: str = "veb") -> None: ...
    def permutation(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def prefix_net(self, k: int) -> NDArray[np.int64]: ...
    def net_at_radius(self, radius: float) -> NDArray[np.int64]: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 1,
        eps: float = 0.0,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def count_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> NDArray[np.int64]: ...
    def verify_invariants(self) -> None: ...
    def structure(self) -> GreedyStructureTuple: ...

def py_greedy_permutation(
    points: NDArray[np.float64],
    metric: str = "euclidean",
    p: float | None = None,
    start: int = 0,
    method: str = "auto",
    approx: float = 1.0,
    max_points: int | None = None,
    min_radius: float | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
def prim_coords_mst(
    points: NDArray[np.float64],
    metric: str = "euclidean",
    p: float | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def prim_square_mst(
    matrix: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...
def prim_condensed_mst(
    n_points: int,
    condensed: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...

class _SegmentTree:
    def __init__(self, values: NDArray[np.float64], op: str = "sum") -> None: ...
    @classmethod
    def from_endpoints(
        cls,
        endpoints: NDArray[np.float64],
        op: str = "sum",
    ) -> _SegmentTree: ...
    @classmethod
    def from_intervals(
        cls,
        intervals: NDArray[np.float64],
        closed: str = "both",
        weights: NDArray[np.float64] | None = None,
        op: str = "sum",
    ) -> _SegmentTree: ...
    @property
    def n(self) -> int: ...
    @property
    def op(self) -> str: ...
    @property
    def capacity(self) -> int: ...
    @property
    def has_endpoints(self) -> bool: ...
    @property
    def n_intervals(self) -> int: ...
    def endpoints(self) -> NDArray[np.float64]: ...
    def query(
        self,
        ranges: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def update_point(self, index: int, value: float) -> None: ...
    def range_add(self, start: int, end: int, delta: float) -> None: ...
    def range_assign(self, start: int, end: int, value: float) -> None: ...
    def query_coord(
        self,
        low: float,
        high: float,
        closed: str = "both",
    ) -> tuple[float, int]: ...
    def range_add_coord(
        self,
        low: float,
        high: float,
        delta: float,
        closed: str = "both",
    ) -> None: ...
    def range_assign_coord(
        self,
        low: float,
        high: float,
        value: float,
        closed: str = "both",
    ) -> None: ...
    def insert_interval(
        self,
        low: float,
        high: float,
        closed: str = "both",
        weight: float = 1.0,
    ) -> int: ...
    def delete_interval(self, interval_id: int) -> bool: ...
    def stab(
        self,
        xs: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...
    def stab_count(self, xs: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def value_at(self, xs: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def measure(self, low: float | None = None, high: float | None = None) -> float: ...
    def n_components(self) -> int: ...
    def max_depth(
        self,
        low: float | None = None,
        high: float | None = None,
    ) -> tuple[float, float | None]: ...
    def find_first_ge(self, start: int, end: int, threshold: float) -> int | None: ...
    def prefix_lower_bound(self, target: float) -> int | None: ...
    def to_array(self) -> NDArray[np.float64]: ...
    def structure(self) -> SegStructureTuple: ...

def union_area_2d(rectangles: NDArray[np.float64]) -> float: ...
def union_perimeter_2d(rectangles: NDArray[np.float64]) -> float: ...

class _IntervalTree:
    def __init__(
        self,
        intervals: NDArray[np.float64],
        points: NDArray[np.float64] | None = None,
    ) -> None: ...
    @property
    def n_intervals(self) -> int: ...
    @property
    def n_points(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def bounds(self) -> tuple[float, float] | None: ...
    def endpoints(self) -> NDArray[np.float64]: ...
    def stab(
        self,
        xs: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...
    def query_overlap(self, low: float, high: float) -> NDArray[np.int64]: ...
    def query_points(self, low: float, high: float) -> NDArray[np.int64]: ...
    def interval_points(self, interval_id: int) -> NDArray[np.int64]: ...
    def structure(self) -> IntervalStructureTuple: ...

class _BTree:
    def __init__(
        self,
        keys: NDArray[np.float64] | None = None,
        values: NDArray[np.int64] | None = None,
        order: int = 16,
    ) -> None: ...
    @property
    def n_entries(self) -> int: ...
    @property
    def order(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def bounds(self) -> tuple[float, float] | None: ...
    def insert(
        self,
        keys: NDArray[np.float64],
        values: NDArray[np.int64] | None = None,
    ) -> None: ...
    def remove(
        self,
        keys: NDArray[np.float64],
        values: NDArray[np.int64] | None = None,
    ) -> NDArray[np.bool_]: ...
    def count_range(self, low: float, high: float) -> int: ...
    def slice(
        self,
        start: int,
        end: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def contains(self, key: float) -> bool: ...
    def rank(self, key: float) -> int: ...
    def select(self, index: int) -> tuple[float, int]: ...
    def predecessor(self, key: float) -> tuple[float, int] | None: ...
    def successor(self, key: float) -> tuple[float, int] | None: ...
    def range_scan(
        self,
        lows: NDArray[np.float64],
        highs: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]: ...
    def entries(self) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def verify_invariants(self) -> None: ...
    def structure(self) -> BTreeStructureTuple: ...

class _SpatialBTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        bounds: tuple[float, float, float, float] | None = None,
        order: int = 16,
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def order(self) -> int: ...
    @property
    def bounds(self) -> tuple[float, float, float, float]: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    def active_points(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def insert(self, points: NDArray[np.float64]) -> NDArray[np.int64]: ...
    def remove(self, point_ids: NDArray[np.int64]) -> NDArray[np.bool_]: ...
    def query_box(
        self,
        lows: NDArray[np.float64],
        highs: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...

def py_morton_encode_2d(
    xs: NDArray[np.uint32],
    ys: NDArray[np.uint32],
) -> NDArray[np.uint64]: ...
def py_morton_decode_2d(
    codes: NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]: ...
def py_morton_encode_3d(
    xs: NDArray[np.uint32],
    ys: NDArray[np.uint32],
    zs: NDArray[np.uint32],
) -> NDArray[np.uint64]: ...
def py_morton_decode_3d(
    codes: NDArray[np.uint64],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]]: ...
def py_hilbert_encode_2d(
    xs: NDArray[np.uint32],
    ys: NDArray[np.uint32],
    bits: int,
) -> NDArray[np.uint64]: ...
def py_hilbert_decode_2d(
    codes: NDArray[np.uint64],
    bits: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]: ...

class _SplitTree:
    def __init__(
        self,
        points: NDArray[np.float64],
        metric: str = "euclidean",
        p: float | None = None,
    ) -> None: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def metric(self) -> str: ...
    @property
    def layout(self) -> str: ...
    @property
    def root_radius(self) -> float: ...
    def enclosing_radius(self, node: int) -> float: ...
    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None: ...
    def points(self) -> NDArray[np.float64]: ...
    def compact(self, layout: str = "veb") -> None: ...
    def verify_invariants(self) -> None: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 1,
        eps: float = 0.0,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def query_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def count_radius(
        self,
        queries: NDArray[np.float64],
        radius: float,
    ) -> NDArray[np.int64]: ...
    def query_box(
        self,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
    ) -> NDArray[np.int64]: ...
    def structure(self) -> SplitStructureTuple: ...

class _Wspd:
    def __init__(
        self,
        tree: _SplitTree | _GreedyTree | _CoverTree,
        s: float,
    ) -> None: ...
    @property
    def s(self) -> float: ...
    @property
    def n_points(self) -> int: ...
    @property
    def n_pairs(self) -> int: ...
    def pairs(self) -> NDArray[np.int64]: ...
    def representative_edges(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def pair_points(self, index: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...
    def verify_invariants(self) -> None: ...
    def closest_pair(self) -> tuple[int, int, float] | None: ...
    def k_closest_pairs(self, k: int) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def spanner(
        self,
        method: str = "wspd",
        t: float | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], float]: ...
    def diameter(self) -> tuple[int, int, float, float, float]: ...
    def all_nearest_neighbors(
        self,
        approx: bool = False,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def mst(
        self,
        method: str = "approx",
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], StatsTuple]: ...

def wspd_build_spanner(
    tree: _SplitTree | _GreedyTree | _CoverTree,
    t: float = 2.0,
    method: str = "greedy",
) -> tuple[NDArray[np.int64], NDArray[np.float64], float]: ...

type NNDescentConfigTuple = tuple[
    int,
    int | None,
    int | None,
    int | None,
    int | None,
    float,
    float,
    float,
    int,
]

class NNDescent:
    def __init__(
        self,
        points: NDArray[np.float64],
        config: NNDescentConfigTuple,
        metric: str = "euclidean",
        p: float | None = None,
    ) -> None: ...
    @staticmethod
    def from_precomputed_square(
        matrix: NDArray[np.float64],
        config: NNDescentConfigTuple,
    ) -> NNDescent: ...
    @staticmethod
    def from_precomputed_condensed(
        n_points: int,
        condensed: NDArray[np.float64],
        config: NNDescentConfigTuple,
    ) -> NNDescent: ...
    @property
    def n_points(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def n_neighbors(self) -> int: ...
    @property
    def metric(self) -> str: ...
    def points(self) -> NDArray[np.float64]: ...
    def condensed_distances(self) -> NDArray[np.float64] | None: ...
    @property
    def stats(self) -> tuple[int, int, int, int, int]: ...
    def neighbor_graph(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def search_graph(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]: ...
    def query_knn(
        self,
        queries: NDArray[np.float64],
        k: int = 10,
        epsilon: float = 0.1,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]: ...
    def structure(
        self,
    ) -> tuple[
        int,
        int,
        int,
        str,
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
        tuple[int, int, int, int, int],
        NDArray[np.float64] | None,
    ]: ...

def has_parallel() -> bool: ...
