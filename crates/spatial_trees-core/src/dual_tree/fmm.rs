//! Dual-tree Taylor Fast Multipole Method (FMM) kernel summation over 2D [`QuadTree`] pairs.
//!
//! Runs directly on the generic [`traverse_dual`] engine (mirroring Yokota 2012,
//! arXiv:1209.3516) in three linear-time passes once the query and source trees are built:
//!
//! 1. **Upward source pass** (`P2M` + `M2M`): [`build_summaries`] accumulates per-cell
//!    [`CellSummary`] moments bottom-up over the reference tree $T_X$.
//! 2. **Dual-tree interaction pass** (`M2L` / `M2P` / `P2P`): [`traverse_dual`] visits
//!    node pairs $(u, v) \in T_Q \times T_X$, accepting well-separated pairs satisfying
//!    $(s_u + s_v) / \|c_u - c_v\|_2 < \theta$ into target-cell [`LocalModel`] Taylor
//!    expansions (or direct leaf `M2P` below `m2p_threshold`) and evaluating near-field
//!    leaf pairs directly via `P2P`.
//! 3. **Downward target pass** (`L2L` + `L2P`): a pre-order walk on $T_Q$ shifts each
//!    parent's local polynomial to its children and evaluates leaf models at target points.

use crate::dual_tree::barnes_hut::{
    BuiltinScalarKernel, BuiltinVectorKernel, CauchyKernel, CellSummary, CentroidSummary,
    GaussianKernel, InverseDistanceKernel, InverseSquareKernel, KernelSum, LaplaceKernel,
    LogarithmicKernel, Matern32Kernel, ScalarCauchyKernel, build_summaries,
};
use crate::dual_tree::{
    DualTreeRule, TraversalConfig, TraversalOrder, TraversalStats, traverse_dual, traverse_dual_dfs,
};
use crate::quadtree::{QuadNode, QuadTree};
use crate::tree::MetricTree;
use crate::types::{Distance, NodeId, PointId, TreeError, err_msg};

/// Target-cell local Taylor model accumulated during dual-tree traversal and shifted top-down.
pub trait LocalModel: Clone + Default + Send + Sync {
    /// Per-target evaluated output type (for example, `f64` scalar or `[f64; 2]` vector).
    type Output: Copy + Default + Send + Sync;

    /// Accumulates another local model sharing the same expansion center into `self`.
    fn add_assign(&mut self, other: &Self);

    /// Translates this local polynomial from parent center $c_p$ to child center
    /// $c_c = c_p + \delta$ (`L2L` downward shift).
    #[must_use]
    fn shift(&self, delta: [f64; 2]) -> Self;

    /// Evaluates this local polynomial at offset $\delta = t - c_u$ (`L2P` leaf evaluation).
    #[must_use]
    fn eval_at(&self, delta: [f64; 2]) -> Self::Output;

    /// Returns `true` when this local model is identically zero.
    #[must_use]
    fn is_zero(&self) -> bool;
}

/// Zeroth-order (constant) local model for scalar-valued kernels ($O(\theta)$ truncation error).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConstantScalarModel {
    /// Constant field value at the target cell center.
    pub val: f64,
}

impl LocalModel for ConstantScalarModel {
    type Output = f64;

    #[inline]
    fn add_assign(&mut self, other: &Self) {
        self.val += other.val;
    }

    #[inline]
    fn shift(&self, _delta: [f64; 2]) -> Self {
        *self
    }

    #[inline]
    fn eval_at(&self, _delta: [f64; 2]) -> f64 {
        self.val
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.val == 0.0
    }
}

/// Zeroth-order (constant) local model for 2D vector-valued kernels ($O(\theta)$ error).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConstantVectorModel {
    /// Constant 2D vector value at the target cell center.
    pub val: [f64; 2],
}

impl LocalModel for ConstantVectorModel {
    type Output = [f64; 2];

    #[inline]
    fn add_assign(&mut self, other: &Self) {
        self.val[0] += other.val[0];
        self.val[1] += other.val[1];
    }

    #[inline]
    fn shift(&self, _delta: [f64; 2]) -> Self {
        *self
    }

    #[inline]
    fn eval_at(&self, _delta: [f64; 2]) -> [f64; 2] {
        self.val
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.val[0] == 0.0 && self.val[1] == 0.0
    }
}

/// First-order (linear) local Taylor model for scalar-valued kernels ($O(\theta^2)$ error):
/// $\Phi(c_u + \delta) \approx \text{val} + \langle \text{grad}, \delta \rangle$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinearScalarModel {
    /// Value $\Phi(c_u)$ at the target cell center.
    pub val: f64,
    /// Gradient $\nabla_t \Phi(c_u)$ with respect to the target coordinate.
    pub grad: [f64; 2],
}

impl LocalModel for LinearScalarModel {
    type Output = f64;

    #[inline]
    fn add_assign(&mut self, other: &Self) {
        self.val += other.val;
        self.grad[0] += other.grad[0];
        self.grad[1] += other.grad[1];
    }

    #[inline]
    fn shift(&self, delta: [f64; 2]) -> Self {
        Self {
            val: self.val + self.grad[0] * delta[0] + self.grad[1] * delta[1],
            grad: self.grad,
        }
    }

    #[inline]
    fn eval_at(&self, delta: [f64; 2]) -> f64 {
        self.val + self.grad[0] * delta[0] + self.grad[1] * delta[1]
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.val == 0.0 && self.grad[0] == 0.0 && self.grad[1] == 0.0
    }
}

/// First-order (linear) local Taylor model for 2D vector-valued kernels ($O(\theta^2)$ error):
/// $\Phi(c_u + \delta) \approx \text{val} + J \, \delta$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinearVectorModel {
    /// Vector value $\Phi(c_u)$ at the target cell center.
    pub val: [f64; 2],
    /// Target-coordinate Jacobian $J_{ij} = \partial \Phi_i / \partial t_j$ at $c_u$.
    pub jac: [[f64; 2]; 2],
}

impl LocalModel for LinearVectorModel {
    type Output = [f64; 2];

    #[inline]
    fn add_assign(&mut self, other: &Self) {
        self.val[0] += other.val[0];
        self.val[1] += other.val[1];
        self.jac[0][0] += other.jac[0][0];
        self.jac[0][1] += other.jac[0][1];
        self.jac[1][0] += other.jac[1][0];
        self.jac[1][1] += other.jac[1][1];
    }

    #[inline]
    fn shift(&self, delta: [f64; 2]) -> Self {
        Self {
            val: [
                self.val[0] + self.jac[0][0] * delta[0] + self.jac[0][1] * delta[1],
                self.val[1] + self.jac[1][0] * delta[0] + self.jac[1][1] * delta[1],
            ],
            jac: self.jac,
        }
    }

    #[inline]
    fn eval_at(&self, delta: [f64; 2]) -> [f64; 2] {
        [
            self.val[0] + self.jac[0][0] * delta[0] + self.jac[0][1] * delta[1],
            self.val[1] + self.jac[1][0] * delta[0] + self.jac[1][1] * delta[1],
        ]
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.val == [0.0, 0.0] && self.jac == [[0.0; 2]; 2]
    }
}

/// Cell-to-cell (`M2L`) interaction interface extending [`KernelSum`] for dual-tree FMM.
pub trait DualKernelSum<S: CellSummary, L: LocalModel<Output = Self::Output>>:
    KernelSum<S>
{
    /// Translates source cell `summary` into a target-cell [`LocalModel`] centered at
    /// `target_center` (`M2L` interaction).
    fn cell_to_cell(&self, target_center: [f64; 2], summary: &S) -> L;
}

impl<S, K> DualKernelSum<S, ConstantScalarModel> for K
where
    S: CellSummary,
    K: KernelSum<S, Output = f64>,
{
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], summary: &S) -> ConstantScalarModel {
        ConstantScalarModel {
            val: self.far_field(target_center, summary),
        }
    }
}

impl<S, K> DualKernelSum<S, ConstantVectorModel> for K
where
    S: CellSummary,
    K: KernelSum<S, Output = [f64; 2]>,
{
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], summary: &S) -> ConstantVectorModel {
        ConstantVectorModel {
            val: self.far_field(target_center, summary),
        }
    }
}

#[inline]
fn radial_vector_linear(rx: f64, ry: f64, c1: f64, c2: f64) -> LinearVectorModel {
    let off = c2 * rx * ry;
    LinearVectorModel {
        val: [c1 * rx, c1 * ry],
        jac: [[c1 + c2 * rx * rx, off], [off, c1 + c2 * ry * ry]],
    }
}

impl DualKernelSum<CentroidSummary, LinearVectorModel> for InverseSquareKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearVectorModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 == 0.0 {
            return LinearVectorModel::default();
        }
        let inv_r2 = r2.recip();
        let c1 = s.weight * inv_r2 * inv_r2.sqrt();
        let c2 = -3.0 * c1 * inv_r2;
        radial_vector_linear(rx, ry, c1, c2)
    }
}

impl DualKernelSum<CentroidSummary, LinearVectorModel> for InverseDistanceKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearVectorModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 == 0.0 {
            return LinearVectorModel::default();
        }
        let inv_r2 = r2.recip();
        let c1 = s.weight * inv_r2;
        let c2 = -2.0 * c1 * inv_r2;
        radial_vector_linear(rx, ry, c1, c2)
    }
}

impl DualKernelSum<CentroidSummary, LinearVectorModel> for CauchyKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearVectorModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let a = self.inv_scale_sq;
        let inv_d = (1.0 + (rx * rx + ry * ry) * a).recip();
        let c1 = s.weight * inv_d * inv_d;
        let c2 = -4.0 * a * c1 * inv_d;
        radial_vector_linear(rx, ry, c1, c2)
    }
}

impl DualKernelSum<CentroidSummary, LinearScalarModel> for GaussianKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearScalarModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let val = s.weight * (-(rx * rx + ry * ry) * self.half_inv_h2).exp();
        let coeff = -self.inv_h2 * val;
        LinearScalarModel {
            val,
            grad: [coeff * rx, coeff * ry],
        }
    }
}

impl DualKernelSum<CentroidSummary, LinearScalarModel> for LogarithmicKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearScalarModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry + self.eps_sq;
        if r2 <= 0.0 {
            return LinearScalarModel::default();
        }
        let coeff = -s.weight / r2;
        LinearScalarModel {
            val: -0.5 * s.weight * r2.ln(),
            grad: [coeff * rx, coeff * ry],
        }
    }
}

impl DualKernelSum<CentroidSummary, LinearScalarModel> for LaplaceKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearScalarModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let r2 = rx * rx + ry * ry;
        if r2 <= 0.0 {
            return LinearScalarModel {
                val: s.weight,
                grad: [0.0, 0.0],
            };
        }
        let r = r2.sqrt();
        let val = s.weight * (-r * self.inv_h).exp();
        let coeff = -self.inv_h * val / r;
        LinearScalarModel {
            val,
            grad: [coeff * rx, coeff * ry],
        }
    }
}

impl DualKernelSum<CentroidSummary, LinearScalarModel> for ScalarCauchyKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearScalarModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let a = self.inv_h2;
        let inv_d = (1.0 + (rx * rx + ry * ry) * a).recip();
        let val = s.weight * inv_d;
        let coeff = -2.0 * a * val * inv_d;
        LinearScalarModel {
            val,
            grad: [coeff * rx, coeff * ry],
        }
    }
}

impl DualKernelSum<CentroidSummary, LinearScalarModel> for Matern32Kernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearScalarModel {
        let rx = target_center[0] - s.centroid[0];
        let ry = target_center[1] - s.centroid[1];
        let r = (rx * rx + ry * ry).sqrt();
        let g = s.weight * (-self.c * r).exp();
        let val = g * (1.0 + self.c * r);
        let coeff = -(self.c * self.c) * g;
        LinearScalarModel {
            val,
            grad: [coeff * rx, coeff * ry],
        }
    }
}

impl DualKernelSum<CentroidSummary, LinearVectorModel> for BuiltinVectorKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearVectorModel {
        match self {
            Self::InverseSquare(k) => k.cell_to_cell(target_center, s),
            Self::InverseDistance(k) => k.cell_to_cell(target_center, s),
            Self::Cauchy(k) => k.cell_to_cell(target_center, s),
        }
    }
}

impl DualKernelSum<CentroidSummary, LinearScalarModel> for BuiltinScalarKernel {
    #[inline]
    fn cell_to_cell(&self, target_center: [f64; 2], s: &CentroidSummary) -> LinearScalarModel {
        match self {
            Self::Gaussian(k) => k.cell_to_cell(target_center, s),
            Self::Logarithmic(k) => k.cell_to_cell(target_center, s),
            Self::Laplace(k) => k.cell_to_cell(target_center, s),
            Self::ScalarCauchy(k) => k.cell_to_cell(target_center, s),
            Self::Matern32(k) => k.cell_to_cell(target_center, s),
        }
    }
}

/// Configuration controlling dual-tree hierarchical kernel summation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualKernelConfig {
    /// Two-sided opening parameter $\theta \ge 0$ accepting $(s_u + s_v) / \|c_u - c_v\|_2 < \theta$.
    /// Setting `0.0` disables far-field acceptance and evaluates exact leaf-to-leaf `P2P`.
    pub theta: f64,
    /// Node-pair visit order used by [`traverse_dual`].
    pub order: TraversalOrder,
    /// Whether cell-level far-field acceptance (`M2L` / `M2P`) is enabled.
    pub pruning: bool,
    /// Skip `(i, i)` self-interactions when `q_tree` and `r_tree` share point indices.
    pub exclude_self: bool,
    /// Target leaf size threshold at or below which accepted pairs evaluate direct `M2P`
    /// instead of accumulating a local `M2L` model (Yokota/Dehnen hybrid; `0` = pure `M2L`).
    pub m2p_threshold: usize,
}

impl Default for DualKernelConfig {
    fn default() -> Self {
        Self {
            theta: 0.5,
            order: TraversalOrder::DepthFirst,
            pruning: true,
            exclude_self: false,
            m2p_threshold: 4,
        }
    }
}

impl DualKernelConfig {
    /// Validates that `theta` is finite and non-negative.
    pub fn validate(&self) -> Result<(), TreeError> {
        if !self.theta.is_finite() || self.theta < 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "theta must be finite and non-negative",
                "theta must be finite and non-negative, got {}",
                self.theta
            )));
        }
        Ok(())
    }
}

/// Diagnostic counters emitted by [`evaluate_dual_kernel_sum`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DualKernelStats {
    /// Total exact point-to-point (`P2P`) leaf evaluations performed.
    pub p2p_evals: u64,
    /// Total cell-to-cell (`M2L`) translations accumulated into target cells.
    pub m2l_evals: u64,
    /// Total cell-to-point (`M2P`) hybrid evaluations performed on small target leaves.
    pub m2p_evals: u64,
    /// Underlying dual-tree traversal diagnostics (`base_cases`, `node_scores`, `prunes`).
    pub traversal: TraversalStats,
}

#[inline]
fn slices_overlap(a: &QuadNode, b: &QuadNode) -> bool {
    a.points_begin < b.points_end && b.points_begin < a.points_end
}

struct FmmRule<'a, S: CellSummary, L: LocalModel<Output = K::Output>, K: DualKernelSum<S, L>> {
    q_tree: &'a QuadTree,
    r_tree: &'a QuadTree,
    values: &'a [S::Value],
    r_summaries: &'a [S],
    kernel: &'a K,
    theta_sq: f64,
    allow_far: bool,
    monochromatic: bool,
    exclude_self: bool,
    m2p_threshold: usize,
    locals: Vec<L>,
    outputs: Vec<K::Output>,
    p2p_evals: u64,
    m2l_evals: u64,
    m2p_evals: u64,
}

impl<'a, S, L, K> DualTreeRule for FmmRule<'a, S, L, K>
where
    S: CellSummary,
    L: LocalModel<Output = K::Output>,
    K: DualKernelSum<S, L>,
{
    #[inline]
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance {
        if self.exclude_self && q_pt == r_pt {
            return 0.0;
        }
        let t = self.q_tree.point_by_id(q_pt);
        let x = self.r_tree.point_by_id(r_pt);
        let delta = self.kernel.direct(t, x, self.values[r_pt as usize]);
        self.kernel
            .accumulate(&mut self.outputs[q_pt as usize], delta);
        self.p2p_evals += 1;
        0.0
    }

    fn eval_leaf_pair(&mut self, q_node: NodeId, r_node: NodeId) -> u64 {
        let qn = self.q_tree.nodes()[q_node as usize];
        let rn = self.r_tree.nodes()[r_node as usize];
        let q_coords = self.q_tree.tree_coords();
        let q_order = self.q_tree.order();
        let r_coords = self.r_tree.tree_coords();
        let r_order = self.r_tree.order();
        let mut count = 0u64;

        for qi in qn.points_begin as usize..qn.points_end as usize {
            let qid = q_order[qi];
            let target = q_coords[qi];
            let mut acc = K::Output::default();
            for ri in rn.points_begin as usize..rn.points_end as usize {
                let rid = r_order[ri];
                if self.exclude_self && qid == rid {
                    continue;
                }
                let delta = self
                    .kernel
                    .direct(target, r_coords[ri], self.values[rid as usize]);
                self.kernel.accumulate(&mut acc, delta);
                count += 1;
            }
            self.kernel.accumulate(&mut self.outputs[qid as usize], acc);
        }
        self.p2p_evals += count;
        count
    }

    #[inline]
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance {
        self.q_tree.min_distance(q_node, self.r_tree, r_node)
    }

    fn try_accept(&mut self, q_node: NodeId, r_node: NodeId) -> Option<u64> {
        if !self.allow_far {
            return None;
        }
        let qn = self.q_tree.nodes()[q_node as usize];
        let rn = self.r_tree.nodes()[r_node as usize];
        let q_count = (qn.points_end - qn.points_begin) as usize;
        let r_count = (rn.points_end - rn.points_begin) as usize;
        if q_count == 0 || r_count == 0 {
            return Some(0);
        }
        if q_count == 1 && r_count == 1 {
            return None;
        }
        if self.monochromatic && slices_overlap(&qn, &rn) {
            return None;
        }
        if self.exclude_self && !self.monochromatic && qn.bbox.intersects(rn.bbox) {
            return None;
        }
        let r_summary = &self.r_summaries[r_node as usize];
        if r_summary.is_empty() {
            return None;
        }

        let q_center = qn.bbox.center();
        let r_center = r_summary.center();
        let dx = q_center[0] - r_center[0];
        let dy = q_center[1] - r_center[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= 0.0 {
            return None;
        }
        let q_side = qn.bbox.max_side();
        let r_side = rn.bbox.max_side();
        let span = q_side + r_side;
        if (span * span) >= self.theta_sq * d2 {
            return None;
        }

        // Hybrid Yokota/Dehnen shortcut: for small target leaves, direct M2P avoids
        // constructing and shifting a local Taylor model.
        if qn.is_leaf() && q_count <= self.m2p_threshold {
            let q_coords = self.q_tree.tree_coords();
            let q_order = self.q_tree.order();
            for qi in qn.points_begin as usize..qn.points_end as usize {
                let qid = q_order[qi];
                let delta = self.kernel.far_field(q_coords[qi], r_summary);
                self.kernel
                    .accumulate(&mut self.outputs[qid as usize], delta);
            }
            let n_evals = q_count as u64;
            self.m2p_evals += n_evals;
            return Some(n_evals);
        }

        let model = self.kernel.cell_to_cell(q_center, r_summary);
        self.locals[q_node as usize].add_assign(&model);
        self.m2l_evals += 1;
        Some(1)
    }
}

/// Evaluates a planar kernel sum via three-pass dual-tree Taylor FMM over `(q_tree, r_tree)`.
///
/// `values` is indexed in **caller input order** of `r_tree` (length `r_tree.num_points()`).
/// Output entries are returned in **caller input order** of `q_tree` (length `q_tree.num_points()`).
/// When `config.theta == 0.0` or `config.pruning == false`, no far-field acceptance occurs
/// and the dual-tree traversal evaluates exact leaf-to-leaf `P2P` sums.
pub fn evaluate_dual_kernel_sum<S, L, K>(
    q_tree: &QuadTree,
    r_tree: &QuadTree,
    values: &[S::Value],
    kernel: &K,
    config: DualKernelConfig,
) -> Result<(Vec<K::Output>, DualKernelStats), TreeError>
where
    S: CellSummary,
    L: LocalModel<Output = K::Output>,
    K: DualKernelSum<S, L>,
{
    evaluate_dual_kernel_sum_inner::<false, S, L, K>(q_tree, r_tree, values, kernel, config)
}

/// Depth-first variant of [`evaluate_dual_kernel_sum`] avoiding `BestFirst`/`BreadthFirst`
/// traverser instantiation for compact WebAssembly bundles.
pub fn evaluate_dual_kernel_sum_dfs<S, L, K>(
    q_tree: &QuadTree,
    r_tree: &QuadTree,
    values: &[S::Value],
    kernel: &K,
    config: DualKernelConfig,
) -> Result<(Vec<K::Output>, DualKernelStats), TreeError>
where
    S: CellSummary,
    L: LocalModel<Output = K::Output>,
    K: DualKernelSum<S, L>,
{
    evaluate_dual_kernel_sum_inner::<true, S, L, K>(q_tree, r_tree, values, kernel, config)
}

fn evaluate_dual_kernel_sum_inner<const DFS_ONLY: bool, S, L, K>(
    q_tree: &QuadTree,
    r_tree: &QuadTree,
    values: &[S::Value],
    kernel: &K,
    config: DualKernelConfig,
) -> Result<(Vec<K::Output>, DualKernelStats), TreeError>
where
    S: CellSummary,
    L: LocalModel<Output = K::Output>,
    K: DualKernelSum<S, L>,
{
    config.validate()?;
    if values.len() != r_tree.num_points() {
        return Err(TreeError::InvalidParameter(format!(
            "values length {} does not match ref_tree n_points {}",
            values.len(),
            r_tree.num_points()
        )));
    }
    if q_tree.num_points() == 0 || r_tree.num_points() == 0 {
        return Ok((
            vec![K::Output::default(); q_tree.num_points()],
            DualKernelStats::default(),
        ));
    }

    // Pass 1: Bottom-up source summaries on r_tree (P2M + M2M).
    let r_summaries = build_summaries::<S>(r_tree, values)?;

    // Pass 2: Dual-tree traversal over (q_tree, r_tree) (M2L / M2P / P2P).
    let mut rule = FmmRule::<S, L, K> {
        q_tree,
        r_tree,
        values,
        r_summaries: &r_summaries,
        kernel,
        theta_sq: config.theta * config.theta,
        allow_far: config.pruning && config.theta > 0.0,
        monochromatic: std::ptr::eq(q_tree, r_tree),
        exclude_self: config.exclude_self,
        m2p_threshold: config.m2p_threshold,
        locals: vec![L::default(); q_tree.num_nodes()],
        outputs: vec![K::Output::default(); q_tree.num_points()],
        p2p_evals: 0,
        m2l_evals: 0,
        m2p_evals: 0,
    };

    let traversal = if DFS_ONLY {
        traverse_dual_dfs(q_tree, r_tree, &mut rule, config.pruning)
    } else {
        let trav_cfg = TraversalConfig {
            order: config.order,
            pruning: config.pruning,
            eps: 0.0,
            exclude_self: config.exclude_self,
        };
        traverse_dual(q_tree, r_tree, &mut rule, trav_cfg)
    };

    // Pass 3: Top-down downward shift (L2L) and leaf target evaluation (L2P) on q_tree.
    if rule.m2l_evals > 0 {
        let q_nodes = q_tree.nodes();
        let q_coords = q_tree.tree_coords();
        let q_order = q_tree.order();
        let mut stack: Vec<NodeId> = Vec::with_capacity(64);
        stack.push(q_tree.root());

        while let Some(uid) = stack.pop() {
            let node = q_nodes[uid as usize];
            let local = rule.locals[uid as usize].clone();
            let center = node.bbox.center();

            if node.is_leaf() {
                if !local.is_zero() {
                    for qi in node.points_begin as usize..node.points_end as usize {
                        let pt = q_coords[qi];
                        let delta = [pt[0] - center[0], pt[1] - center[1]];
                        let val = local.eval_at(delta);
                        kernel.accumulate(&mut rule.outputs[q_order[qi] as usize], val);
                    }
                }
            } else {
                let has_local = !local.is_zero();
                for cid in node.child_range() {
                    if has_local {
                        let child_center = q_nodes[cid as usize].bbox.center();
                        let shift_vec = [child_center[0] - center[0], child_center[1] - center[1]];
                        let shifted = local.shift(shift_vec);
                        rule.locals[cid as usize].add_assign(&shifted);
                    }
                    stack.push(cid);
                }
            }
        }
    }

    let stats = DualKernelStats {
        p2p_evals: rule.p2p_evals,
        m2l_evals: rule.m2l_evals,
        m2p_evals: rule.m2p_evals,
        traversal,
    };
    Ok((rule.outputs, stats))
}
