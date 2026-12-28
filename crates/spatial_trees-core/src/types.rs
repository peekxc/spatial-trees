//! Fundamental index aliases, result containers, and error types for `spatial_trees-core`.

#[cfg(feature = "ndarray")]
use std::borrow::Cow;
use std::fmt;

/// Formats a detailed error string in standard builds, or emits a static message under
/// `compact-errors` so `core::fmt::float` (`flt2dec`) tables are excluded from WASM binaries.
#[cfg(not(feature = "compact-errors"))]
macro_rules! err_msg {
    ($static_msg:expr, $($arg:tt)+) => {
        format!($($arg)+)
    };
}

/// Formats a detailed error string in standard builds, or emits a static message under
/// `compact-errors` so `core::fmt::float` (`flt2dec`) tables are excluded from WASM binaries.
#[cfg(feature = "compact-errors")]
macro_rules! err_msg {
    ($static_msg:expr, $($arg:tt)+) => {
        String::from($static_msg)
    };
}

pub(crate) use err_msg;

/// Implements `PartialEq`, `Eq`, `PartialOrd`, and `Ord` for a heap entry type from a single
/// total order `|a, b| cmp`, so equality always agrees with the ordering.
macro_rules! impl_total_ord {
    ($t:ty, |$a:ident, $b:ident| $cmp:expr) => {
        impl PartialEq for $t {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other).is_eq()
            }
        }

        impl Eq for $t {}

        impl PartialOrd for $t {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        impl Ord for $t {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                let ($a, $b) = (self, other);
                $cmp
            }
        }
    };
}

pub(crate) use impl_total_ord;

/// Zero-dependency borrowed 2D row-major coordinate view `(nrows, ncols)`.
#[derive(Debug, Clone, Copy)]
pub struct FlatMatrix<'a> {
    data: &'a [f64],
    nrows: usize,
    ncols: usize,
}

impl<'a> FlatMatrix<'a> {
    /// Constructs a validated row-major view from flat row-major slice `data` and width `dim`.
    ///
    /// # Errors
    /// Returns [`TreeError::InvalidParameter`] if `dim == 0` or `data.len()` is not divisible by `dim`.
    pub fn from_slice(data: &'a [f64], dim: usize) -> Result<Self, TreeError> {
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        if !data.len().is_multiple_of(dim) {
            return Err(TreeError::InvalidParameter(err_msg!(
                "flat coordinate length is not divisible by dim",
                "flat length {} is not divisible by dim {dim}",
                data.len()
            )));
        }
        Ok(Self {
            data,
            nrows: data.len() / dim,
            ncols: dim,
        })
    }

    /// Returns the underlying row-major coordinate slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &'a [f64] {
        self.data
    }

    /// Returns `(nrows, ncols)`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Returns the number of rows.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

/// Borrows a contiguous 2D row-major `ArrayView2` without copying, or packs a strided view
/// into a `Vec`, validating that every coordinate is finite.
#[cfg(feature = "ndarray")]
pub(crate) fn borrow_array_view<'a>(
    view: ndarray::ArrayView2<'a, f64>,
) -> Result<Cow<'a, [f64]>, TreeError> {
    if let Some(slice) = view.to_slice() {
        ensure_all_finite(slice, "points")?;
        return Ok(Cow::Borrowed(slice));
    }
    let mut buf = Vec::with_capacity(view.len());
    for row in view.rows() {
        for &val in row {
            if !val.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "points contains NaN or infinite values".to_string(),
                ));
            }
            buf.push(val);
        }
    }
    Ok(Cow::Owned(buf))
}

/// Compact 0-based identifier referencing a point in the caller's input order.
pub type PointId = u32;

/// Compact 0-based identifier referencing a node in a contiguous tree arena.
pub type NodeId = u32;

/// Sentinel node identifier denoting an absent child or parent link.
pub const NULL_NODE: NodeId = u32::MAX;

/// Canonical scalar distance type used across all metrics and tree queries.
pub type Distance = f64;

/// Compressed Sparse Row (CSR) representation of a variable-degree neighbor graph.
///
/// For query point `i` in `0..num_rows`, its neighbor point identifiers occupy
/// `indices[indptr[i]..indptr[i + 1]]` with corresponding distances in
/// `data[indptr[i]..indptr[i + 1]]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrGraph {
    /// Row pointer offsets of length `num_rows + 1`.
    pub indptr: Vec<usize>,
    /// Neighbor point identifiers in caller index order.
    pub indices: Vec<PointId>,
    /// Distances corresponding one-to-one with `indices`.
    pub data: Vec<Distance>,
}

impl CsrGraph {
    /// Creates an empty CSR graph with `num_rows` empty rows.
    #[must_use]
    pub fn empty(num_rows: usize) -> Self {
        Self {
            indptr: vec![0; num_rows + 1],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Returns the number of query rows encoded in the CSR graph.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }

    /// Returns the total number of stored directed neighbor entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }
}

/// Dense fixed-$k$ nearest-neighbor query output in row-major `(num_queries, k)` layout.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnResult {
    /// Number of query points.
    pub num_queries: usize,
    /// Number of neighbors returned per query point (clamped to `min(k, n_ref)`).
    pub k: usize,
    /// Flat row-major neighbor identifiers of length `num_queries * k`.
    pub indices: Vec<PointId>,
    /// Flat row-major neighbor distances of length `num_queries * k`.
    pub distances: Vec<Distance>,
}

impl KnnResult {
    /// Creates an empty $k$-NN result with the specified query count and neighbor count.
    #[must_use]
    pub fn empty(num_queries: usize, k: usize) -> Self {
        Self {
            num_queries,
            k,
            indices: Vec::new(),
            distances: Vec::new(),
        }
    }
}

/// Errors raised when constructing trees or validating query parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum TreeError {
    /// Invalid numeric or structural parameter supplied by the caller.
    InvalidParameter(String),
    /// Dimensionality mismatch between reference points and query points or bounds.
    DimensionMismatch { expected: usize, actual: usize },
    /// Point count exceeds the `u32` arena index capacity.
    CapacityExceeded { count: usize },
    /// Metric is incompatible with the requested tree structure.
    UnsupportedMetric(String),
    /// Non-finite (`NaN` or infinite) coordinate or distance encountered.
    NonFiniteValue(String),
    /// Structural invariant violated during verification.
    InvariantViolation(String),
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::CapacityExceeded { count } => {
                write!(f, "point count {count} exceeds u32 index capacity")
            }
            Self::UnsupportedMetric(msg) => write!(f, "unsupported metric: {msg}"),
            Self::NonFiniteValue(msg) => write!(f, "non-finite value: {msg}"),
            Self::InvariantViolation(msg) => write!(f, "invariant violation: {msg}"),
        }
    }
}

impl std::error::Error for TreeError {}

/// Validates that every value in `slice` is finite (`!is_nan && !is_infinite`).
pub(crate) fn ensure_all_finite(slice: &[f64], label: &str) -> Result<(), TreeError> {
    if slice.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(TreeError::NonFiniteValue(format!(
            "{label} contains NaN or infinite values"
        )))
    }
}

/// Validates that a query or bound dimension `actual` equals the indexed dimension `expected`.
macro_rules! ensure_dim {
    ($expected:expr, $actual:expr $(,)?) => {
        let (expected, actual): (usize, usize) = ($expected, $actual);
        if expected != actual {
            return Err($crate::types::TreeError::DimensionMismatch { expected, actual });
        }
    };
}

/// Validates that a closed query radius is non-negative and not `NaN` (`+inf` is allowed).
macro_rules! ensure_radius {
    ($radius:expr $(,)?) => {
        let radius: $crate::types::Distance = $radius;
        if radius.is_nan() || radius < 0.0 {
            return Err($crate::types::TreeError::InvalidParameter(
                $crate::types::err_msg!(
                    "radius must be non-negative and non-NaN",
                    "radius must be non-negative and non-NaN, got {radius}"
                ),
            ));
        }
    };
}

/// Validates that an approximation tolerance `eps` is finite and non-negative.
macro_rules! ensure_eps {
    ($eps:expr $(,)?) => {
        let eps: f64 = $eps;
        if !eps.is_finite() || eps < 0.0 {
            return Err($crate::types::TreeError::InvalidParameter(
                $crate::types::err_msg!(
                    "eps must be finite and >= 0",
                    "eps must be finite and >= 0, got {eps}"
                ),
            ));
        }
    };
}

/// Validates a [`FlatMatrix`] of query rows against the indexed dimension `dim` and returns
/// its finite row-major coordinates with the row count.
pub(crate) fn flat_rows<'a>(
    queries: FlatMatrix<'a>,
    dim: usize,
) -> Result<(&'a [f64], usize), TreeError> {
    ensure_dim!(dim, queries.ncols());
    ensure_all_finite(queries.as_slice(), "points")?;
    Ok((queries.as_slice(), queries.nrows()))
}

/// Validates an `ArrayView2` of query rows against the indexed dimension `dim` and returns
/// its finite row-major coordinates (borrowed when contiguous) with the row count.
#[cfg(feature = "ndarray")]
pub(crate) fn query_rows(
    queries: ndarray::ArrayView2<'_, f64>,
    dim: usize,
) -> Result<(Cow<'_, [f64]>, usize), TreeError> {
    ensure_dim!(dim, queries.ncols());
    Ok((borrow_array_view(queries)?, queries.nrows()))
}

/// Copies an `ArrayView2` into an owned row-major `Vec`, validating that every coordinate is
/// finite.
#[cfg(feature = "ndarray")]
pub(crate) fn collect_rows(view: ndarray::ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    Ok(borrow_array_view(view)?.into_owned())
}

/// Returns the inverse of permutation `order`, mapping each caller point ID to its position.
pub(crate) fn inverse_permutation(order: &[PointId]) -> Vec<PointId> {
    let mut inv = vec![0 as PointId; order.len()];
    for (pos, &pid) in order.iter().enumerate() {
        inv[pid as usize] = pos as PointId;
    }
    inv
}

/// Validates that `x` is finite, reporting [`TreeError::NonFiniteValue`] with `msg` otherwise.
macro_rules! ensure_finite {
    ($x:expr, $msg:expr $(,)?) => {
        if !f64::is_finite($x) {
            return Err($crate::types::TreeError::NonFiniteValue($msg.to_string()));
        }
    };
}

/// Validates that every value in `xs` is finite, reporting [`TreeError::NonFiniteValue`] with
/// `msg` otherwise.
macro_rules! ensure_finite_values {
    ($xs:expr, $msg:expr $(,)?) => {
        if $xs.iter().any(|v: &f64| !v.is_finite()) {
            return Err($crate::types::TreeError::NonFiniteValue($msg.to_string()));
        }
    };
}

pub(crate) use {ensure_dim, ensure_eps, ensure_finite, ensure_finite_values, ensure_radius};

/// Validates that `count` fits strictly below [`NULL_NODE`] so every index is representable.
pub(crate) fn ensure_u32_capacity(count: usize) -> Result<(), TreeError> {
    if count < NULL_NODE as usize {
        Ok(())
    } else {
        Err(TreeError::CapacityExceeded { count })
    }
}
