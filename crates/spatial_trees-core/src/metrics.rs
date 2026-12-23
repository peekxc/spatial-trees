//! Exact metric traits, built-in $L_p$ / angular / precomputed metrics, and mutual-reachability wrappers.

use crate::bounds::{
    AabbView, interval_max_gap, interval_min_gap, point_interval_max_gap, point_interval_min_gap,
};
use crate::types::{Distance, PointId, TreeError, ensure_all_finite, err_msg};

/// Exact metric on $\mathbb{R}^d$ with optional monotone raw-distance fast paths and AABB bounds.
///
/// For $L_p$ metrics where a monotone proxy (such as squared Euclidean distance) avoids
/// repeated roots inside inner search loops, `raw_distance`, `finalize_distance`, and
/// `raw_from_distance` form an order-preserving pair on $[0, \infty)$.
pub trait Metric: Clone + Send + Sync {
    /// Returns the exact metric distance $d(a, b) \ge 0$ between coordinate slices.
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance;

    /// Returns a non-negative monotone proxy for $d(a, b)$ used in inner loops.
    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.distance(a, b)
    }

    /// Converts a raw proxy distance back into the true metric distance.
    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw
    }

    /// Converts a true metric distance threshold into its raw proxy equivalent.
    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        dist
    }

    /// Returns `true` when axis-aligned hyper-rectangle bounds are exact for this metric.
    #[inline]
    fn supports_aabb(&self) -> bool {
        false
    }

    /// Returns the exact updated raw lower bound when a single coordinate gap
    /// increases from `old_gap` to `new_gap` (`new_gap >= old_gap >= 0.0`), or `None`
    /// if this metric does not support $O(1)$ incremental AABB updates.
    #[inline]
    fn advance_aabb_raw(
        &self,
        _cur_raw: Distance,
        _new_gap: Distance,
        _old_gap: Distance,
    ) -> Option<Distance> {
        None
    }

    /// Returns the updated raw upper bound when a single coordinate maximum gap
    /// shrinks from `old_max` to `new_max` (`old_max >= new_max >= 0.0`).
    #[inline]
    fn shrink_aabb_max_raw(
        &self,
        cur_max_raw: Distance,
        _new_max: Distance,
        _old_max: Distance,
    ) -> Distance {
        cur_max_raw
    }

    /// Returns the corresponding [`LpMetric`] variant when this metric is a built-in $L_p$
    /// metric, enabling one-time dispatch outside hot query loops.
    #[inline]
    fn lp_kind(&self) -> Option<LpMetric> {
        None
    }

    /// Lower bound (in raw units) from `point` to any point contained in `aabb`.
    #[inline]
    fn min_raw_point_aabb(&self, _point: &[f64], _aabb: AabbView<'_>) -> Distance {
        0.0
    }

    /// Upper bound (in raw units) from `point` to any point contained in `aabb`.
    #[inline]
    fn max_raw_point_aabb(&self, _point: &[f64], _aabb: AabbView<'_>) -> Distance {
        f64::INFINITY
    }

    /// Lower bound (in raw units) between any point in `a` and any point in `b`.
    #[inline]
    fn min_raw_aabb_aabb(&self, _a: AabbView<'_>, _b: AabbView<'_>) -> Distance {
        0.0
    }

    /// Upper bound (in raw units) between any point in `a` and any point in `b`.
    #[inline]
    fn max_raw_aabb_aabb(&self, _a: AabbView<'_>, _b: AabbView<'_>) -> Distance {
        f64::INFINITY
    }

    /// Finalized exact lower bound from `point` to `aabb`.
    #[inline]
    fn min_dist_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        self.finalize_distance(self.min_raw_point_aabb(point, aabb))
    }

    /// Finalized exact upper bound from `point` to `aabb`.
    #[inline]
    fn max_dist_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        self.finalize_distance(self.max_raw_point_aabb(point, aabb))
    }

    /// Finalized exact lower bound between `a` and `b`.
    #[inline]
    fn min_dist_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        self.finalize_distance(self.min_raw_aabb_aabb(a, b))
    }

    /// Finalized exact upper bound between `a` and `b`.
    #[inline]
    fn max_dist_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        self.finalize_distance(self.max_raw_aabb_aabb(a, b))
    }

    /// Returns a canonical human-readable identifier for this metric.
    fn name(&self) -> String;
}

/// Standard Euclidean ($L_2$) metric with squared-distance inner-loop fast path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Euclidean;

impl Metric for Euclidean {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.raw_distance(a, b).sqrt()
    }

    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| {
            let d = x - y;
            acc + d * d
        })
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw.max(0.0).sqrt()
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        if dist.is_infinite() {
            f64::INFINITY
        } else {
            dist * dist
        }
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn advance_aabb_raw(
        &self,
        cur_raw: Distance,
        new_gap: Distance,
        old_gap: Distance,
    ) -> Option<Distance> {
        Some(cur_raw + (new_gap - old_gap) * (new_gap + old_gap))
    }

    #[inline]
    fn shrink_aabb_max_raw(
        &self,
        cur_max_raw: Distance,
        new_max: Distance,
        old_max: Distance,
    ) -> Distance {
        (cur_max_raw - (old_max - new_max) * (old_max + new_max)).max(0.0)
    }

    #[inline]
    fn lp_kind(&self) -> Option<LpMetric> {
        Some(LpMetric::Euclidean)
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point.iter().zip(aabb.min.iter()).zip(aabb.max.iter()).fold(
            0.0_f64,
            |acc, ((&x, &lo), &hi)| {
                let g = point_interval_min_gap(x, lo, hi);
                acc + g * g
            },
        )
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point.iter().zip(aabb.min.iter()).zip(aabb.max.iter()).fold(
            0.0_f64,
            |acc, ((&x, &lo), &hi)| {
                let g = point_interval_max_gap(x, lo, hi);
                acc + g * g
            },
        )
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        match a.min.len() {
            2 => {
                let g0 = interval_min_gap(a.min[0], a.max[0], b.min[0], b.max[0]);
                let g1 = interval_min_gap(a.min[1], a.max[1], b.min[1], b.max[1]);
                g0 * g0 + g1 * g1
            }
            3 => {
                let g0 = interval_min_gap(a.min[0], a.max[0], b.min[0], b.max[0]);
                let g1 = interval_min_gap(a.min[1], a.max[1], b.min[1], b.max[1]);
                let g2 = interval_min_gap(a.min[2], a.max[2], b.min[2], b.max[2]);
                g0 * g0 + g1 * g1 + g2 * g2
            }
            4 => {
                let g0 = interval_min_gap(a.min[0], a.max[0], b.min[0], b.max[0]);
                let g1 = interval_min_gap(a.min[1], a.max[1], b.min[1], b.max[1]);
                let g2 = interval_min_gap(a.min[2], a.max[2], b.min[2], b.max[2]);
                let g3 = interval_min_gap(a.min[3], a.max[3], b.min[3], b.max[3]);
                (g0 * g0 + g1 * g1) + (g2 * g2 + g3 * g3)
            }
            _ => a
                .min
                .iter()
                .zip(a.max.iter())
                .zip(b.min.iter().zip(b.max.iter()))
                .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                    let g = interval_min_gap(a_lo, a_hi, b_lo, b_hi);
                    acc + g * g
                }),
        }
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                let g = interval_max_gap(a_lo, a_hi, b_lo, b_hi);
                acc + g * g
            })
    }

    fn name(&self) -> String {
        "euclidean".to_string()
    }
}

/// Manhattan / taxicab ($L_1$) metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Manhattan;

impl Metric for Manhattan {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (&x, &y)| acc + (x - y).abs())
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn advance_aabb_raw(
        &self,
        cur_raw: Distance,
        new_gap: Distance,
        old_gap: Distance,
    ) -> Option<Distance> {
        Some(cur_raw + (new_gap - old_gap))
    }

    #[inline]
    fn shrink_aabb_max_raw(
        &self,
        cur_max_raw: Distance,
        new_max: Distance,
        old_max: Distance,
    ) -> Distance {
        (cur_max_raw - (old_max - new_max)).max(0.0)
    }

    #[inline]
    fn lp_kind(&self) -> Option<LpMetric> {
        Some(LpMetric::Manhattan)
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_min_gap(x, lo, hi)
            })
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_max_gap(x, lo, hi)
            })
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_min_gap(a_lo, a_hi, b_lo, b_hi)
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_max_gap(a_lo, a_hi, b_lo, b_hi)
            })
    }

    fn name(&self) -> String {
        "manhattan".to_string()
    }
}

/// Chebyshev / maximum-coordinate ($L_\infty$) metric.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Chebyshev;

impl Metric for Chebyshev {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn advance_aabb_raw(
        &self,
        cur_raw: Distance,
        new_gap: Distance,
        _old_gap: Distance,
    ) -> Option<Distance> {
        Some(cur_raw.max(new_gap))
    }

    #[inline]
    fn lp_kind(&self) -> Option<LpMetric> {
        Some(LpMetric::Chebyshev)
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc.max(point_interval_min_gap(x, lo, hi))
            })
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc.max(point_interval_max_gap(x, lo, hi))
            })
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc.max(interval_min_gap(a_lo, a_hi, b_lo, b_hi))
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc.max(interval_max_gap(a_lo, a_hi, b_lo, b_hi))
            })
    }

    fn name(&self) -> String {
        "chebyshev".to_string()
    }
}

/// General Minkowski ($L_p$) metric for finite $p \ge 1$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Minkowski {
    p: f64,
    inv_p: f64,
}

impl Minkowski {
    /// Constructs an $L_p$ metric after verifying that `p` is finite and `p >= 1.0`.
    pub fn new(p: f64) -> Result<Self, TreeError> {
        if !p.is_finite() || p < 1.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "Minkowski order p must be finite and >= 1.0",
                "Minkowski order p must be finite and >= 1.0, got {p}"
            )));
        }
        Ok(Self { p, inv_p: 1.0 / p })
    }

    /// Returns the Minkowski exponent $p$.
    #[inline]
    #[must_use]
    pub fn p(&self) -> f64 {
        self.p
    }
}

impl Metric for Minkowski {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.finalize_distance(self.raw_distance(a, b))
    }

    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (&x, &y)| acc + (x - y).abs().powf(self.p))
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        raw.max(0.0).powf(self.inv_p)
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        if dist.is_infinite() {
            f64::INFINITY
        } else {
            dist.powf(self.p)
        }
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn advance_aabb_raw(
        &self,
        cur_raw: Distance,
        new_gap: Distance,
        old_gap: Distance,
    ) -> Option<Distance> {
        Some(cur_raw + (new_gap.powf(self.p) - old_gap.powf(self.p)).max(0.0))
    }

    #[inline]
    fn shrink_aabb_max_raw(
        &self,
        cur_max_raw: Distance,
        new_max: Distance,
        old_max: Distance,
    ) -> Distance {
        (cur_max_raw - (old_max.powf(self.p) - new_max.powf(self.p)).max(0.0)).max(0.0)
    }

    #[inline]
    fn lp_kind(&self) -> Option<LpMetric> {
        Some(LpMetric::Minkowski(*self))
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_min_gap(x, lo, hi).powf(self.p)
            })
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        point
            .iter()
            .zip(aabb.min.iter())
            .zip(aabb.max.iter())
            .fold(0.0_f64, |acc, ((&x, &lo), &hi)| {
                acc + point_interval_max_gap(x, lo, hi).powf(self.p)
            })
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_min_gap(a_lo, a_hi, b_lo, b_hi).powf(self.p)
            })
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        a.min
            .iter()
            .zip(a.max.iter())
            .zip(b.min.iter().zip(b.max.iter()))
            .fold(0.0_f64, |acc, ((&a_lo, &a_hi), (&b_lo, &b_hi))| {
                acc + interval_max_gap(a_lo, a_hi, b_lo, b_hi).powf(self.p)
            })
    }

    fn name(&self) -> String {
        err_msg!("minkowski", "minkowski({})", self.p)
    }
}

/// Enum-dispatched coordinate-separable $L_p$ metric used by AABB-based spatial trees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LpMetric {
    /// Euclidean ($L_2$) metric.
    Euclidean,
    /// Manhattan ($L_1$) metric.
    Manhattan,
    /// Chebyshev ($L_\infty$) metric.
    Chebyshev,
    /// General Minkowski ($L_p$) metric with $p \ge 1$.
    Minkowski(Minkowski),
}

impl LpMetric {
    /// Constructs an [`LpMetric`] from a canonical string name and optional Minkowski order `p`.
    pub fn from_spec(name: &str, p: Option<f64>) -> Result<Self, TreeError> {
        match name {
            "euclidean" | "l2" => Ok(Self::Euclidean),
            "manhattan" | "cityblock" | "l1" => Ok(Self::Manhattan),
            "chebyshev" | "linf" | "max" => Ok(Self::Chebyshev),
            "minkowski" | "lp" => {
                let order = p.unwrap_or(2.0);
                if order == f64::INFINITY {
                    Ok(Self::Chebyshev)
                } else if (order - 1.0).abs() == 0.0 {
                    Ok(Self::Manhattan)
                } else if (order - 2.0).abs() == 0.0 {
                    Ok(Self::Euclidean)
                } else {
                    Ok(Self::Minkowski(Minkowski::new(order)?))
                }
            }
            other => Err(TreeError::UnsupportedMetric(format!(
                "KdTree requires an Lp metric ('euclidean', 'manhattan', 'chebyshev', 'minkowski'), got '{other}'"
            ))),
        }
    }
}

macro_rules! dispatch_lp {
    ($self:expr, $method:ident ( $($arg:expr),* )) => {
        match $self {
            Self::Euclidean => Euclidean.$method($($arg),*),
            Self::Manhattan => Manhattan.$method($($arg),*),
            Self::Chebyshev => Chebyshev.$method($($arg),*),
            Self::Minkowski(m) => m.$method($($arg),*),
        }
    };
}

impl Metric for LpMetric {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        dispatch_lp!(self, distance(a, b))
    }

    #[inline]
    fn raw_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        dispatch_lp!(self, raw_distance(a, b))
    }

    #[inline]
    fn finalize_distance(&self, raw: Distance) -> Distance {
        dispatch_lp!(self, finalize_distance(raw))
    }

    #[inline]
    fn raw_from_distance(&self, dist: Distance) -> Distance {
        dispatch_lp!(self, raw_from_distance(dist))
    }

    #[inline]
    fn supports_aabb(&self) -> bool {
        true
    }

    #[inline]
    fn advance_aabb_raw(
        &self,
        cur_raw: Distance,
        new_gap: Distance,
        old_gap: Distance,
    ) -> Option<Distance> {
        dispatch_lp!(self, advance_aabb_raw(cur_raw, new_gap, old_gap))
    }

    #[inline]
    fn shrink_aabb_max_raw(
        &self,
        cur_max_raw: Distance,
        new_max: Distance,
        old_max: Distance,
    ) -> Distance {
        dispatch_lp!(self, shrink_aabb_max_raw(cur_max_raw, new_max, old_max))
    }

    #[inline]
    fn lp_kind(&self) -> Option<LpMetric> {
        Some(*self)
    }

    #[inline]
    fn min_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        dispatch_lp!(self, min_raw_point_aabb(point, aabb))
    }

    #[inline]
    fn max_raw_point_aabb(&self, point: &[f64], aabb: AabbView<'_>) -> Distance {
        dispatch_lp!(self, max_raw_point_aabb(point, aabb))
    }

    #[inline]
    fn min_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        dispatch_lp!(self, min_raw_aabb_aabb(a, b))
    }

    #[inline]
    fn max_raw_aabb_aabb(&self, a: AabbView<'_>, b: AabbView<'_>) -> Distance {
        dispatch_lp!(self, max_raw_aabb_aabb(a, b))
    }

    fn name(&self) -> String {
        dispatch_lp!(self, name())
    }
}

/// Angular (cosine) metric $d_\angle(x, y) = \arccos(\langle \hat{x}, \hat{y} \rangle) \in [0, \pi]$.
///
/// Unlike raw cosine dissimilarity $1 - \cos(x, y)$, angular distance satisfies the triangle
/// inequality on non-zero vectors and is therefore directly usable by metric-space trees
/// such as `CoverTree`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Angular;

impl Metric for Angular {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let denom = (na * nb).sqrt();
        if denom == 0.0 {
            if na == 0.0 && nb == 0.0 {
                return 0.0;
            }
            return std::f64::consts::FRAC_PI_2;
        }
        (dot / denom).clamp(-1.0, 1.0).acos()
    }

    fn name(&self) -> String {
        "cosine".to_string()
    }
}

/// Normalized Hamming metric $d_{\text{H}}(x, y) = \frac{1}{d}\sum_{j=0}^{d-1} \mathbf{1}[x_j \ne y_j] \in [0, 1]$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hamming;

impl Metric for Hamming {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return 0.0;
        }
        let mismatches = a.iter().zip(b.iter()).filter(|&(&x, &y)| x != y).count();
        mismatches as f64 / a.len() as f64
    }

    fn name(&self) -> String {
        "hamming".to_string()
    }
}

/// Canberra metric $d_{\text{Can}}(x, y) = \sum_{j=0}^{d-1} \frac{|x_j - y_j|}{|x_j| + |y_j|}$ (with $0/0 = 0$).
///
/// Satisfies the triangle inequality on all of $\mathbb{R}^d$ and weights relative
/// differences near zero more heavily than $L_1$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Canberra;

impl Metric for Canberra {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).fold(0.0_f64, |acc, (&x, &y)| {
            let denom = x.abs() + y.abs();
            if denom == 0.0 {
                acc
            } else {
                acc + (x - y).abs() / denom
            }
        })
    }

    fn name(&self) -> String {
        "canberra".to_string()
    }
}

/// Great-circle (haversine) geodesic metric on the unit sphere $S^2$ in radians.
///
/// Expects 2D coordinates `(latitude, longitude)` in radians and returns angular geodesic
/// distance in $[0, \pi]$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Haversine;

impl Metric for Haversine {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), 2);
        debug_assert_eq!(b.len(), 2);
        let dlat = 0.5 * (b[0] - a[0]);
        let dlon = 0.5 * (b[1] - a[1]);
        let slat = dlat.sin();
        let slon = dlon.sin();
        let h = slat * slat + a[0].cos() * b[0].cos() * slon * slon;
        2.0 * h.clamp(0.0, 1.0).sqrt().asin()
    }

    fn name(&self) -> String {
        "haversine".to_string()
    }
}

/// Weighted Jaccard (Ruzicka) metric on non-negative vectors $\mathbb{R}_{\ge 0}^d$.
///
/// Computed as $\frac{\sum_j |x_j - y_j|}{\sum_j \max(x_j, y_j)} \in [0, 1]$ (with $0/0 = 0$),
/// which generalizes standard binary set Jaccard distance and satisfies the triangle
/// inequality across $\mathbb{R}_{\ge 0}^d$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Jaccard;

impl Metric for Jaccard {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let (mut diff, mut denom) = (0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            diff += (x - y).abs();
            denom += x.max(y);
        }
        if denom == 0.0 {
            0.0
        } else {
            (diff / denom).clamp(0.0, 1.0)
        }
    }

    fn name(&self) -> String {
        "jaccard".to_string()
    }
}

/// Jensen–Shannon metric $\sqrt{\mathrm{JSD}(\hat{p}, \hat{q})} \in [0, \sqrt{\ln 2}]$ on non-negative histograms.
///
/// Input vectors are normalized to probability distributions internally (natural logarithm,
/// matching `scipy.spatial.distance.jensenshannon`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JensenShannon;

impl Metric for JensenShannon {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let sa: f64 = a.iter().sum();
        let sb: f64 = b.iter().sum();
        if sa == 0.0 && sb == 0.0 {
            return 0.0;
        }
        if sa == 0.0 || sb == 0.0 {
            return std::f64::consts::LN_2.sqrt();
        }
        let inv_a = 1.0 / sa;
        let inv_b = 1.0 / sb;
        let mut jsd = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let p = x * inv_a;
            let q = y * inv_b;
            let m = 0.5 * (p + q);
            if p > 0.0 {
                jsd += p * (p / m).ln();
            }
            if q > 0.0 {
                jsd += q * (q / m).ln();
            }
        }
        (0.5 * jsd).max(0.0).sqrt()
    }

    fn name(&self) -> String {
        "jensen_shannon".to_string()
    }
}

/// Hellinger metric $d_{\text{Hel}}(p, q) = \frac{1}{\sqrt{2}} \|\sqrt{\hat{p}} - \sqrt{\hat{q}}\|_2 \in [0, 1]$.
///
/// Normalizes non-negative inputs to probability vectors internally and forms an exact
/// Hilbertian metric on the probability simplex.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hellinger;

impl Metric for Hellinger {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        debug_assert_eq!(a.len(), b.len());
        let sa: f64 = a.iter().sum();
        let sb: f64 = b.iter().sum();
        if sa == 0.0 && sb == 0.0 {
            return 0.0;
        }
        if sa == 0.0 || sb == 0.0 {
            return 1.0;
        }
        let inv_a = 1.0 / sa;
        let inv_b = 1.0 / sb;
        let mut acc = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x * inv_a).sqrt() - (y * inv_b).sqrt();
            acc += d * d;
        }
        (0.5 * acc).max(0.0).sqrt().min(1.0)
    }

    fn name(&self) -> String {
        "hellinger".to_string()
    }
}

/// Unified runtime metric enum for metric-space trees (`CoverTree`, `GreedyTree`) and Prim MST.
#[derive(Debug, Clone, PartialEq)]
pub enum GeneralMetric {
    /// Euclidean ($L_2$) metric.
    Euclidean,
    /// Manhattan ($L_1$) metric.
    Manhattan,
    /// Chebyshev ($L_\infty$) metric.
    Chebyshev,
    /// Minkowski ($L_p$) metric with $p \ge 1$.
    Minkowski(Minkowski),
    /// Angular (cosine) metric $d_\angle(x, y) = \arccos(\langle \hat{x}, \hat{y}\rangle)$.
    Cosine,
    /// Normalized Hamming metric on discrete vectors.
    Hamming,
    /// Canberra metric on $\mathbb{R}^d$.
    Canberra,
    /// Haversine geodesic metric on 2D `(lat, lon)` coordinates in radians.
    Haversine,
    /// Weighted Jaccard (Ruzicka) metric on $\mathbb{R}_{\ge 0}^d$.
    Jaccard,
    /// Jensen–Shannon metric ($\sqrt{\mathrm{JSD}}$) on non-negative distributions.
    JensenShannon,
    /// Hellinger metric on non-negative distributions.
    Hellinger,
    /// Arbitrary finite metric space supplied as a symmetric distance matrix.
    Precomputed(Precomputed),
}

impl GeneralMetric {
    /// Parses a coordinate-space metric name and optional Minkowski exponent `p`.
    pub fn from_spec(name: &str, p: Option<f64>) -> Result<Self, TreeError> {
        match name {
            "euclidean" | "l2" => Ok(Self::Euclidean),
            "manhattan" | "cityblock" | "l1" => Ok(Self::Manhattan),
            "chebyshev" | "linf" | "max" => Ok(Self::Chebyshev),
            "cosine" | "angular" => Ok(Self::Cosine),
            "hamming" => Ok(Self::Hamming),
            "canberra" => Ok(Self::Canberra),
            "haversine" => Ok(Self::Haversine),
            "jaccard" | "ruzicka" => Ok(Self::Jaccard),
            "jensen_shannon" | "jsd" => Ok(Self::JensenShannon),
            "hellinger" => Ok(Self::Hellinger),
            "minkowski" | "lp" => {
                let order = p.unwrap_or(2.0);
                if order == f64::INFINITY {
                    Ok(Self::Chebyshev)
                } else if (order - 1.0).abs() == 0.0 {
                    Ok(Self::Manhattan)
                } else if (order - 2.0).abs() == 0.0 {
                    Ok(Self::Euclidean)
                } else {
                    Ok(Self::Minkowski(Minkowski::new(order)?))
                }
            }
            other => Err(TreeError::UnsupportedMetric(format!(
                "unsupported metric '{other}'"
            ))),
        }
    }

    /// Validates domain preconditions (e.g., 2D for haversine, non-negative for statistical metrics).
    pub fn validate_points(&self, coords: &[f64], dim: usize) -> Result<(), TreeError> {
        match self {
            Self::Haversine if dim != 2 => Err(TreeError::InvalidParameter(format!(
                "haversine metric requires 2D (latitude, longitude) coordinates in radians, got dim={dim}"
            ))),
            Self::Jaccard | Self::JensenShannon | Self::Hellinger
                if coords.iter().any(|&v| v < 0.0) =>
            {
                Err(TreeError::InvalidParameter(format!(
                    "{} metric requires non-negative coordinates",
                    self.name()
                )))
            }
            _ => Ok(()),
        }
    }

    /// Returns the canonical human-readable name of this metric.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Euclidean => Euclidean.name(),
            Self::Manhattan => Manhattan.name(),
            Self::Chebyshev => Chebyshev.name(),
            Self::Minkowski(m) => m.name(),
            Self::Cosine => Angular.name(),
            Self::Hamming => Hamming.name(),
            Self::Canberra => Canberra.name(),
            Self::Haversine => Haversine.name(),
            Self::Jaccard => Jaccard.name(),
            Self::JensenShannon => JensenShannon.name(),
            Self::Hellinger => Hellinger.name(),
            Self::Precomputed(_) => "precomputed".to_string(),
        }
    }

    /// Evaluates the coordinate distance between two slices of equal dimension.
    #[inline]
    #[must_use]
    pub fn coord_distance(&self, a: &[f64], b: &[f64]) -> Distance {
        match self {
            Self::Euclidean => Euclidean.distance(a, b),
            Self::Manhattan => Manhattan.distance(a, b),
            Self::Chebyshev => Chebyshev.distance(a, b),
            Self::Minkowski(m) => m.distance(a, b),
            Self::Cosine => Angular.distance(a, b),
            Self::Hamming => Hamming.distance(a, b),
            Self::Canberra => Canberra.distance(a, b),
            Self::Haversine => Haversine.distance(a, b),
            Self::Jaccard => Jaccard.distance(a, b),
            Self::JensenShannon => JensenShannon.distance(a, b),
            Self::Hellinger => Hellinger.distance(a, b),
            Self::Precomputed(_) => 0.0,
        }
    }
}

impl Metric for GeneralMetric {
    #[inline]
    fn distance(&self, a: &[f64], b: &[f64]) -> Distance {
        self.coord_distance(a, b)
    }

    fn name(&self) -> String {
        GeneralMetric::name(self)
    }
}

/// Arbitrary finite metric space defined by a precomputed symmetric distance matrix.
///
/// Stores the strict upper triangle in condensed row-major form so memory scales as
/// $\binom{n}{2}$ while lookups execute in $O(1)$ time.
#[derive(Debug, Clone, PartialEq)]
pub struct Precomputed {
    n: usize,
    condensed: Vec<Distance>,
}

impl Precomputed {
    /// Creates a precomputed metric from a condensed upper-triangle distance vector of length $\binom{n}{2}$.
    pub fn from_condensed(n: usize, condensed: Vec<Distance>) -> Result<Self, TreeError> {
        let expected = n.saturating_mul(n.saturating_sub(1)) / 2;
        if condensed.len() != expected {
            return Err(TreeError::InvalidParameter(format!(
                "condensed distance vector length must be {expected} for n={n}, got {}",
                condensed.len()
            )));
        }
        ensure_all_finite(&condensed, "precomputed distances")?;
        if condensed.iter().any(|&d| d < 0.0) {
            return Err(TreeError::InvalidParameter(
                "precomputed distances must be non-negative".to_string(),
            ));
        }
        Ok(Self { n, condensed })
    }

    /// Creates a precomputed metric from a row-major square $n \times n$ symmetric distance matrix.
    pub fn from_square(n: usize, matrix: &[Distance]) -> Result<Self, TreeError> {
        if matrix.len() != n * n {
            return Err(TreeError::InvalidParameter(format!(
                "square distance matrix must have length {}, got {}",
                n * n,
                matrix.len()
            )));
        }
        ensure_all_finite(matrix, "precomputed distance matrix")?;
        let mut condensed = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                let dij = matrix[i * n + j];
                if dij < 0.0 {
                    return Err(TreeError::InvalidParameter(
                        "precomputed distances must be non-negative".to_string(),
                    ));
                }
                condensed.push(dij);
            }
        }
        Ok(Self { n, condensed })
    }

    /// Returns the number of points in the finite metric space.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` when the finite metric space is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns $d(i, j)$ in $O(1)$ time for point indices `i, j < n`.
    #[inline]
    #[must_use]
    pub fn distance_ids(&self, i: PointId, j: PointId) -> Distance {
        let (a, b) = (i as usize, j as usize);
        if a == b {
            return 0.0;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let idx = lo * self.n - (lo * (lo + 1)) / 2 + (hi - lo - 1);
        self.condensed[idx]
    }
}

/// Mutual-reachability distance wrapper $d_{\text{mreach}, k}(x, y) = \max\{\text{core}(x), \text{core}(y), d(x, y)\}$.
#[derive(Debug, Clone, PartialEq)]
pub struct MutualReachability<M> {
    inner: M,
    core_distances: Vec<Distance>,
}

impl<M> MutualReachability<M> {
    /// Wraps `inner` with validated non-negative finite per-point core distances.
    pub fn new(inner: M, core_distances: Vec<Distance>) -> Result<Self, TreeError> {
        ensure_all_finite(&core_distances, "core distances")?;
        if core_distances.iter().any(|&c| c < 0.0) {
            return Err(TreeError::InvalidParameter(
                "core distances must be non-negative".to_string(),
            ));
        }
        Ok(Self {
            inner,
            core_distances,
        })
    }

    /// Returns a reference to the underlying base metric.
    #[inline]
    #[must_use]
    pub fn inner(&self) -> &M {
        &self.inner
    }

    /// Returns the slice of per-point core distances.
    #[inline]
    #[must_use]
    pub fn core_distances(&self) -> &[Distance] {
        &self.core_distances
    }

    /// Evaluates the mutual-reachability distance between point IDs `i` and `j` given base distance `base_dist`.
    #[inline]
    #[must_use]
    pub fn combine(&self, i: PointId, j: PointId, base_dist: Distance) -> Distance {
        if i == j {
            return 0.0;
        }
        self.core_distances[i as usize]
            .max(self.core_distances[j as usize])
            .max(base_dist)
    }
}

/// Unrolled squared Euclidean distance shared by metric-tree and prepared-metric kernels.
#[inline(always)]
pub(crate) fn euclid_dist_sq_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    match n {
        2 => {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            d0 * d0 + d1 * d1
        }
        3 => {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            let d2 = a[2] - b[2];
            d0 * d0 + d1 * d1 + d2 * d2
        }
        4 => {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            let d2 = a[2] - b[2];
            let d3 = a[3] - b[3];
            (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)
        }
        _ => {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let (ca, ra) = a.as_chunks::<4>();
            let (cb, rb) = b.as_chunks::<4>();
            for (xa, xb) in ca.iter().zip(cb.iter()) {
                let d0 = xa[0] - xb[0];
                let d1 = xa[1] - xb[1];
                let d2 = xa[2] - xb[2];
                let d3 = xa[3] - xb[3];
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for (&xa, &xb) in ra.iter().zip(rb.iter()) {
                let d = xa - xb;
                sum += d * d;
            }
            sum
        }
    }
}

/// Pre-transformed coordinate representations for isometric or normalizing metrics.
///
/// Avoids repeated trig, square-root, norm, and sum normalizations inside hot build and
/// query loops while remaining mathematically identical to [`GeneralMetric::coord_distance`].
#[derive(Debug, Clone)]
pub(crate) enum PreparedCoords {
    /// Metric uses raw caller coordinates directly (zero extra memory).
    None,
    /// Unit 3D Cartesian embedding of 2D `(lat, lon)` radians for `Haversine`.
    Haversine3D { unit: Vec<[f64; 3]> },
    /// Elementwise $\sqrt{p_j / (2\sum p)}$ embedding for `Hellinger` (exact $L_2$).
    HellingerRoot {
        data: Vec<f64>,
        is_zero: Vec<u8>,
        dim: usize,
    },
    /// Unit-norm vectors $\hat{x} = x / \|x\|_2$ for angular `Cosine`.
    CosineUnit {
        data: Vec<f64>,
        is_zero: Vec<u8>,
        dim: usize,
    },
    /// Normalized probabilities $p_j$ and precomputed $p_j \ln p_j$ for `JensenShannon`.
    JensenShannon {
        probs: Vec<f64>,
        plnp: Vec<f64>,
        is_zero: Vec<u8>,
        dim: usize,
    },
}

/// Reusable scratch buffer holding a single pre-transformed query vector.
#[derive(Debug, Clone, Default)]
pub(crate) struct PreparedQuery {
    unit3: [f64; 3],
    buf: Vec<f64>,
    aux: Vec<f64>,
    is_zero: bool,
}

#[inline]
fn encode_haversine(pt: &[f64]) -> [f64; 3] {
    let (slat, clat) = pt[0].sin_cos();
    let (slon, clon) = pt[1].sin_cos();
    [clat * clon, clat * slon, slat]
}

#[inline]
fn haversine_3d_dist(a: [f64; 3], b: [f64; 3]) -> Distance {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let half_chord = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
    2.0 * half_chord.min(1.0).asin()
}

#[inline]
fn js_prepared_dist(pa: &[f64], ha: &[f64], pb: &[f64], hb: &[f64]) -> Distance {
    let mut jsd = 0.0_f64;
    for i in 0..pa.len() {
        let p = pa[i];
        let q = pb[i];
        let s = p + q;
        if s <= 0.0 {
            continue;
        }
        let diff = p - q;
        if diff.abs() < 0.05 * s {
            // Exact Taylor expansion of (s/2)[(1+d)ln(1+d) + (1-d)ln(1-d)] avoids cancellation.
            let d = diff / s;
            let d2 = d * d;
            let poly = 1.0 + d2 * (1.0 / 6.0 + d2 * (1.0 / 15.0 + d2 * (1.0 / 28.0 + d2 / 45.0)));
            jsd += 0.5 * s * d2 * poly;
        } else {
            jsd += ha[i] + hb[i] - s * (0.5 * s).ln();
        }
    }
    (0.5 * jsd).max(0.0).sqrt()
}

#[inline]
fn encode_hellinger_row(row: &[f64], dst: &mut [f64]) -> bool {
    let sum: f64 = row.iter().sum();
    if sum == 0.0 {
        dst.fill(0.0);
        return true;
    }
    let scale = 0.5 / sum;
    for (d_slot, &v) in dst.iter_mut().zip(row.iter()) {
        *d_slot = (v * scale).sqrt();
    }
    false
}

#[inline]
fn encode_cosine_row(row: &[f64], dst: &mut [f64]) -> bool {
    let norm_sq: f64 = row.iter().map(|&v| v * v).sum();
    if norm_sq == 0.0 {
        dst.fill(0.0);
        return true;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for (d_slot, &v) in dst.iter_mut().zip(row.iter()) {
        *d_slot = v * inv_norm;
    }
    false
}

#[inline]
fn encode_js_row(row: &[f64], p_dst: &mut [f64], h_dst: &mut [f64]) -> bool {
    let sum: f64 = row.iter().sum();
    if sum == 0.0 {
        p_dst.fill(0.0);
        h_dst.fill(0.0);
        return true;
    }
    let inv_s = 1.0 / sum;
    for j in 0..row.len() {
        let p = row[j] * inv_s;
        p_dst[j] = p;
        h_dst[j] = if p > 0.0 { p * p.ln() } else { 0.0 };
    }
    false
}

#[inline]
fn hellinger_encoded_dist(za: bool, zb: bool, a: &[f64], b: &[f64]) -> Distance {
    if za || zb {
        return if za == zb { 0.0 } else { 1.0 };
    }
    euclid_dist_sq_unrolled(a, b).sqrt().min(1.0)
}

#[inline]
fn cosine_encoded_dist(za: bool, zb: bool, a: &[f64], b: &[f64]) -> Distance {
    if za || zb {
        return if za == zb {
            0.0
        } else {
            std::f64::consts::FRAC_PI_2
        };
    }
    let half_chord = 0.5 * euclid_dist_sq_unrolled(a, b).sqrt();
    2.0 * half_chord.min(1.0).asin()
}

#[inline]
fn js_encoded_dist(za: bool, zb: bool, pa: &[f64], ha: &[f64], pb: &[f64], hb: &[f64]) -> Distance {
    if za || zb {
        return if za == zb {
            0.0
        } else {
            std::f64::consts::LN_2.sqrt()
        };
    }
    js_prepared_dist(pa, ha, pb, hb)
}

impl PreparedCoords {
    /// Builds a pre-transformed coordinate cache for `metric`, or `PreparedCoords::None`.
    pub(crate) fn build(metric: &GeneralMetric, coords: &[f64], n: usize, dim: usize) -> Self {
        match metric {
            GeneralMetric::Haversine => Self::Haversine3D {
                unit: (0..n)
                    .map(|i| encode_haversine(&coords[i * 2..(i + 1) * 2]))
                    .collect(),
            },
            GeneralMetric::Hellinger => {
                let mut data = vec![0.0_f64; n * dim];
                let mut is_zero = vec![0u8; n];
                for i in 0..n {
                    let row = &coords[i * dim..(i + 1) * dim];
                    is_zero[i] =
                        u8::from(encode_hellinger_row(row, &mut data[i * dim..(i + 1) * dim]));
                }
                Self::HellingerRoot { data, is_zero, dim }
            }
            GeneralMetric::Cosine => {
                let mut data = vec![0.0_f64; n * dim];
                let mut is_zero = vec![0u8; n];
                for i in 0..n {
                    let row = &coords[i * dim..(i + 1) * dim];
                    is_zero[i] =
                        u8::from(encode_cosine_row(row, &mut data[i * dim..(i + 1) * dim]));
                }
                Self::CosineUnit { data, is_zero, dim }
            }
            GeneralMetric::JensenShannon => {
                let mut probs = vec![0.0_f64; n * dim];
                let mut plnp = vec![0.0_f64; n * dim];
                let mut is_zero = vec![0u8; n];
                for i in 0..n {
                    let row = &coords[i * dim..(i + 1) * dim];
                    let rng = i * dim..(i + 1) * dim;
                    is_zero[i] =
                        u8::from(encode_js_row(row, &mut probs[rng.clone()], &mut plnp[rng]));
                }
                Self::JensenShannon {
                    probs,
                    plnp,
                    is_zero,
                    dim,
                }
            }
            _ => Self::None,
        }
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub(crate) fn clear(&mut self) {
        match self {
            Self::None => {}
            Self::Haversine3D { unit } => unit.clear(),
            Self::HellingerRoot { data, is_zero, .. } | Self::CosineUnit { data, is_zero, .. } => {
                data.clear();
                is_zero.clear();
            }
            Self::JensenShannon {
                probs,
                plnp,
                is_zero,
                ..
            } => {
                probs.clear();
                plnp.clear();
                is_zero.clear();
            }
        }
    }

    pub(crate) fn push_point(&mut self, row: &[f64]) {
        match self {
            Self::None => {}
            Self::Haversine3D { unit } => unit.push(encode_haversine(row)),
            Self::HellingerRoot { data, is_zero, dim } => {
                let start = data.len();
                data.resize(start + *dim, 0.0);
                is_zero.push(u8::from(encode_hellinger_row(row, &mut data[start..])));
            }
            Self::CosineUnit { data, is_zero, dim } => {
                let start = data.len();
                data.resize(start + *dim, 0.0);
                is_zero.push(u8::from(encode_cosine_row(row, &mut data[start..])));
            }
            Self::JensenShannon {
                probs,
                plnp,
                is_zero,
                dim,
            } => {
                let start = probs.len();
                probs.resize(start + *dim, 0.0);
                plnp.resize(start + *dim, 0.0);
                is_zero.push(u8::from(encode_js_row(
                    row,
                    &mut probs[start..],
                    &mut plnp[start..],
                )));
            }
        }
    }

    pub(crate) fn remove_point(&mut self, idx: usize) {
        match self {
            Self::None => {}
            Self::Haversine3D { unit } => {
                unit.remove(idx);
            }
            Self::HellingerRoot { data, is_zero, dim }
            | Self::CosineUnit { data, is_zero, dim } => {
                is_zero.remove(idx);
                let start = idx * *dim;
                data.drain(start..start + *dim);
            }
            Self::JensenShannon {
                probs,
                plnp,
                is_zero,
                dim,
            } => {
                is_zero.remove(idx);
                let start = idx * *dim;
                probs.drain(start..start + *dim);
                plnp.drain(start..start + *dim);
            }
        }
    }

    /// Evaluates the exact distance between indexed point `i` and indexed point `j` (in `other`).
    #[inline]
    pub(crate) fn dist_pair(&self, i: PointId, other: &Self, j: PointId) -> Distance {
        let a = i as usize;
        let b = j as usize;
        match (self, other) {
            (Self::Haversine3D { unit: ua }, Self::Haversine3D { unit: ub }) => {
                haversine_3d_dist(ua[a], ub[b])
            }
            (
                Self::HellingerRoot {
                    data: da,
                    is_zero: za,
                    dim,
                },
                Self::HellingerRoot {
                    data: db,
                    is_zero: zb,
                    ..
                },
            ) => {
                let d = *dim;
                hellinger_encoded_dist(
                    za[a] != 0,
                    zb[b] != 0,
                    &da[a * d..(a + 1) * d],
                    &db[b * d..(b + 1) * d],
                )
            }
            (
                Self::CosineUnit {
                    data: da,
                    is_zero: za,
                    dim,
                },
                Self::CosineUnit {
                    data: db,
                    is_zero: zb,
                    ..
                },
            ) => {
                let d = *dim;
                cosine_encoded_dist(
                    za[a] != 0,
                    zb[b] != 0,
                    &da[a * d..(a + 1) * d],
                    &db[b * d..(b + 1) * d],
                )
            }
            (
                Self::JensenShannon {
                    probs: pa,
                    plnp: ha,
                    is_zero: za,
                    dim,
                },
                Self::JensenShannon {
                    probs: pb,
                    plnp: hb,
                    is_zero: zb,
                    ..
                },
            ) => {
                let d = *dim;
                js_encoded_dist(
                    za[a] != 0,
                    zb[b] != 0,
                    &pa[a * d..(a + 1) * d],
                    &ha[a * d..(a + 1) * d],
                    &pb[b * d..(b + 1) * d],
                    &hb[b * d..(b + 1) * d],
                )
            }
            _ => 0.0,
        }
    }

    /// Prepares a single external coordinate query into `out` once before a tree traversal.
    #[inline]
    pub(crate) fn prepare_query(&self, query: &[f64], out: &mut PreparedQuery) {
        match self {
            Self::None => {}
            Self::Haversine3D { .. } => {
                out.unit3 = encode_haversine(query);
                out.is_zero = false;
            }
            Self::HellingerRoot { dim, .. } => {
                out.buf.resize(*dim, 0.0);
                out.is_zero = encode_hellinger_row(query, &mut out.buf);
            }
            Self::CosineUnit { dim, .. } => {
                out.buf.resize(*dim, 0.0);
                out.is_zero = encode_cosine_row(query, &mut out.buf);
            }
            Self::JensenShannon { dim, .. } => {
                out.buf.resize(*dim, 0.0);
                out.aux.resize(*dim, 0.0);
                out.is_zero = encode_js_row(query, &mut out.buf, &mut out.aux);
            }
        }
    }

    /// Evaluates the exact distance between indexed point `id` and a pre-transformed query `pq`.
    #[inline]
    pub(crate) fn dist_prepared_query(&self, id: PointId, pq: &PreparedQuery) -> Distance {
        let a = id as usize;
        match self {
            Self::Haversine3D { unit } => haversine_3d_dist(unit[a], pq.unit3),
            Self::HellingerRoot { data, is_zero, dim } => {
                let d = *dim;
                hellinger_encoded_dist(
                    is_zero[a] != 0,
                    pq.is_zero,
                    &data[a * d..(a + 1) * d],
                    &pq.buf,
                )
            }
            Self::CosineUnit { data, is_zero, dim } => {
                let d = *dim;
                cosine_encoded_dist(
                    is_zero[a] != 0,
                    pq.is_zero,
                    &data[a * d..(a + 1) * d],
                    &pq.buf,
                )
            }
            Self::JensenShannon {
                probs,
                plnp,
                is_zero,
                dim,
            } => {
                let d = *dim;
                js_encoded_dist(
                    is_zero[a] != 0,
                    pq.is_zero,
                    &probs[a * d..(a + 1) * d],
                    &plnp[a * d..(a + 1) * d],
                    &pq.buf,
                    &pq.aux,
                )
            }
            Self::None => 0.0,
        }
    }
}
