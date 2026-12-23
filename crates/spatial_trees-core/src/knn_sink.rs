//! Shared single-query top-$k$ candidate sinks, priority entries, and parent-distance bounds.
//!
//! Consolidates the L1-resident sorted array (`k <= 32`), 1-register (`k == 1`), and binary
//! max-heap (`k > 32`) candidate buffers used across `KdTree`, `QuadTree`, `SplitTree`,
//! `CoverTree`, `GreedyTree`, and `dual_tree::knn`, preserving zero-branch specialization for
//! hot Euclidean k-d tree searches.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::types::{Distance, NULL_NODE, NodeId, PointId};

/// Maximum $k$ served by the L1-resident flat sorted array before falling back to a max-heap.
pub(crate) const SMALL_K_MAX: usize = 32;

/// Target integer type for writing sorted $k$-NN caller point IDs (`u32` or zero-copy `i64`).
pub(crate) trait KnnIndexTarget: Copy + Send + Sync {
    fn from_point_id(id: PointId) -> Self;
}

impl KnnIndexTarget for PointId {
    #[inline(always)]
    fn from_point_id(id: PointId) -> Self {
        id
    }
}

impl KnnIndexTarget for i64 {
    #[inline(always)]
    fn from_point_id(id: PointId) -> Self {
        i64::from(id)
    }
}

/// Max-heap candidate entry ordered by `(dist, id)` so ties break toward smaller caller `PointId`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MaxNeighbor {
    pub(crate) dist: Distance,
    pub(crate) id: PointId,
}

impl PartialEq for MaxNeighbor {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}

impl Eq for MaxNeighbor {}

impl PartialOrd for MaxNeighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxNeighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Best-first search queue entry ordered by smallest `(lb, center_dist, node)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MinNodeEntry {
    pub(crate) lb: Distance,
    pub(crate) center_dist: Distance,
    pub(crate) node: NodeId,
}

impl PartialEq for MinNodeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.lb.to_bits() == other.lb.to_bits() && self.node == other.node
    }
}

impl Eq for MinNodeEntry {}

impl PartialOrd for MinNodeEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinNodeEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lb
            .total_cmp(&self.lb)
            .then_with(|| other.center_dist.total_cmp(&self.center_dist))
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// L1-resident sorted array for `1 <= k <= SMALL_K_MAX` (matches `pykdtree` & `ANN`).
pub(crate) struct SmallKnnSink {
    k: usize,
    dists: [f64; SMALL_K_MAX],
    ids: [PointId; SMALL_K_MAX],
}

impl SmallKnnSink {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            dists: [f64::INFINITY; SMALL_K_MAX],
            ids: [NULL_NODE; SMALL_K_MAX],
        }
    }

    #[inline(always)]
    pub(crate) fn reset(&mut self, k: usize) {
        self.k = k;
        self.dists[..k].fill(f64::INFINITY);
        self.ids[..k].fill(NULL_NODE);
    }

    #[inline(always)]
    pub(crate) fn worst_raw(&self) -> f64 {
        // SAFETY: `1 <= k <= SMALL_K_MAX`.
        unsafe { *self.dists.get_unchecked(self.k - 1) }
    }

    #[inline(always)]
    pub(crate) fn try_insert(&mut self, raw_dist: f64, id: PointId) {
        let last = self.k - 1;
        let wd = unsafe { *self.dists.get_unchecked(last) };
        if raw_dist > wd || (raw_dist == wd && id >= unsafe { *self.ids.get_unchecked(last) }) {
            return;
        }
        let mut pos = last;
        while pos > 0 {
            let pd = unsafe { *self.dists.get_unchecked(pos - 1) };
            let pid = unsafe { *self.ids.get_unchecked(pos - 1) };
            if pd > raw_dist || (pd == raw_dist && pid > id) {
                unsafe {
                    *self.dists.get_unchecked_mut(pos) = pd;
                    *self.ids.get_unchecked_mut(pos) = pid;
                }
                pos -= 1;
            } else {
                break;
            }
        }
        unsafe {
            *self.dists.get_unchecked_mut(pos) = raw_dist;
            *self.ids.get_unchecked_mut(pos) = id;
        }
    }

    #[inline]
    pub(crate) fn write_sorted_with<I: KnnIndexTarget>(
        &self,
        map_dist: impl Fn(Distance) -> Distance,
        idx_row: &mut [I],
        dist_row: &mut [Distance],
    ) {
        for slot in 0..self.k {
            idx_row[slot] = I::from_point_id(self.ids[slot]);
            dist_row[slot] = map_dist(self.dists[slot]);
        }
    }
}

/// Binary max-heap candidate sink for `k > SMALL_K_MAX`.
pub(crate) struct HeapKnnSink {
    k: usize,
    heap: BinaryHeap<MaxNeighbor>,
    tmp: Vec<MaxNeighbor>,
}

impl HeapKnnSink {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
            tmp: Vec::with_capacity(k),
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self, k: usize) {
        self.k = k;
        self.heap.clear();
    }

    #[inline]
    pub(crate) fn worst_raw(&self) -> f64 {
        if self.heap.len() == self.k {
            self.heap.peek().map_or(f64::INFINITY, |h| h.dist)
        } else {
            f64::INFINITY
        }
    }

    #[inline]
    pub(crate) fn try_insert(&mut self, dist: f64, id: PointId) {
        let candidate = MaxNeighbor { dist, id };
        if self.heap.len() < self.k {
            self.heap.push(candidate);
        } else if let Some(&top) = self.heap.peek()
            && candidate < top
        {
            self.heap.pop();
            self.heap.push(candidate);
        }
    }

    #[inline]
    pub(crate) fn write_sorted_with<I: KnnIndexTarget>(
        &mut self,
        map_dist: impl Fn(Distance) -> Distance,
        idx_row: &mut [I],
        dist_row: &mut [Distance],
    ) {
        self.tmp.clear();
        while let Some(item) = self.heap.pop() {
            self.tmp.push(item);
        }
        for (slot, item) in self.tmp.iter().rev().enumerate() {
            idx_row[slot] = I::from_point_id(item.id);
            dist_row[slot] = map_dist(item.dist);
        }
    }
}

/// Unified single-query top-$k$ candidate sink (1-register `k == 1`, L1-resident array
/// `2 <= k <= 32`, and binary max-heap `k > 32`).
#[allow(clippy::large_enum_variant)]
pub(crate) enum TopKSink {
    One { dist: Distance, id: PointId },
    Small(SmallKnnSink),
    Heap(HeapKnnSink),
}

impl TopKSink {
    pub(crate) fn new(k: usize) -> Self {
        if k == 1 {
            Self::One {
                dist: f64::INFINITY,
                id: NULL_NODE,
            }
        } else if k <= SMALL_K_MAX {
            Self::Small(SmallKnnSink::new(k))
        } else {
            Self::Heap(HeapKnnSink::new(k))
        }
    }

    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        match self {
            Self::One { dist, id } => {
                *dist = f64::INFINITY;
                *id = NULL_NODE;
            }
            Self::Small(s) => s.reset(s.k),
            Self::Heap(h) => h.reset(h.k),
        }
    }

    #[inline(always)]
    pub(crate) fn reset_with_k(&mut self, k: usize) {
        match self {
            Self::One { dist, id } => {
                *dist = f64::INFINITY;
                *id = NULL_NODE;
            }
            Self::Small(s) => s.reset(k),
            Self::Heap(h) => h.reset(k),
        }
    }

    #[inline(always)]
    pub(crate) fn bound(&self) -> Distance {
        match self {
            Self::One { dist, .. } => *dist,
            Self::Small(s) => s.worst_raw(),
            Self::Heap(h) => h.worst_raw(),
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, dist: Distance, id: PointId) {
        match self {
            Self::One {
                dist: best_d,
                id: best_id,
            } => {
                if dist < *best_d || (dist == *best_d && id < *best_id) {
                    *best_d = dist;
                    *best_id = id;
                }
            }
            Self::Small(s) => s.try_insert(dist, id),
            Self::Heap(h) => h.try_insert(dist, id),
        }
    }

    #[inline]
    pub(crate) fn write_sorted_with<I: KnnIndexTarget>(
        &mut self,
        map_dist: impl Fn(Distance) -> Distance,
        idx_row: &mut [I],
        dist_row: &mut [Distance],
    ) {
        match self {
            Self::One { dist, id } => {
                idx_row[0] = I::from_point_id(*id);
                dist_row[0] = map_dist(*dist);
            }
            Self::Small(s) => s.write_sorted_with(map_dist, idx_row, dist_row),
            Self::Heap(h) => h.write_sorted_with(map_dist, idx_row, dist_row),
        }
    }

    #[inline]
    pub(crate) fn write_sorted(&mut self, idx_row: &mut [PointId], dist_row: &mut [Distance]) {
        self.write_sorted_with(|d| d, idx_row, dist_row);
    }
}

/// Encodes an exact `f64` parent-child distance into `f32`, using `NaN` on overflow so IEEE-754
/// comparisons safely disable parent-distance pruning without branching.
#[inline(always)]
pub(crate) fn encode_parent_dist(d: Distance) -> f32 {
    if d.is_finite() && d <= f32::MAX as f64 {
        d as f32
    } else {
        f32::NAN
    }
}

/// Conservative two-sided triangle-inequality lower bound on `min_{x in subtree(c)} d(q, x)`
/// from known `d(q, p)` and `f32`-cached `d(p, c)` (returns `NaN` when `d_pc_f32` is `NaN`).
#[inline(always)]
pub(crate) fn parent_dist_lower_bound(
    d_qp: Distance,
    d_pc_f32: f32,
    child_radius: Distance,
) -> Distance {
    let d_pc = f64::from(d_pc_f32);
    (d_qp - d_pc).abs() - (d_pc * 1e-6 + 1e-12) - child_radius
}

/// Conservative triangle-inequality upper bound on `max_{x in subtree(c)} d(q, x)` from known
/// `d(q, p)` and `f32`-cached `d(p, c)` (returns `NaN` when `d_pc_f32` is `NaN`).
#[inline(always)]
pub(crate) fn parent_dist_upper_bound(
    d_qp: Distance,
    d_pc_f32: f32,
    child_radius: Distance,
) -> Distance {
    let d_pc = f64::from(d_pc_f32);
    d_qp + d_pc + (d_pc * 1e-6 + 1e-12) + child_radius
}
