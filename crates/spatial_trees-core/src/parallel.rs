//! Optional Rayon parallelism helpers gated behind the `parallel` Cargo feature.
//!
//! When compiled without `parallel` (including `wasm32-unknown-unknown` builds), every
//! helper compiles down to a zero-overhead sequential loop reusing a single scratch buffer.

use crate::types::{CsrGraph, Distance, PointId};

/// Minimum batch size before dispatching work across Rayon worker threads.
#[cfg(feature = "parallel")]
pub(crate) const PAR_THRESHOLD: usize = 256;

/// Returns `true` if `spatial_trees-core` was compiled with the `parallel` feature enabled.
#[must_use]
pub const fn has_parallel() -> bool {
    cfg!(feature = "parallel")
}

/// Maps `0..len` to `Vec<T>` reusing one per-thread scratch state `S`.
#[inline]
pub(crate) fn map_with_scratch<T, S, Init, F>(len: usize, init: Init, f: F) -> Vec<T>
where
    T: Send,
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> T + Sync,
{
    #[cfg(feature = "parallel")]
    if len >= PAR_THRESHOLD {
        use rayon::prelude::*;
        return (0..len)
            .into_par_iter()
            .map_init(init, |scratch, i| f(scratch, i))
            .collect();
    }
    let mut scratch = init();
    (0..len).map(|i| f(&mut scratch, i)).collect()
}

/// Fills flat `(num_queries, k_eff)` k-NN index/distance buffers reusing one per-thread scratch `S`.
#[inline]
pub(crate) fn fill_knn_with_scratch<S, Init, F>(
    num_queries: usize,
    k_eff: usize,
    init: Init,
    f: F,
) -> (Vec<PointId>, Vec<Distance>)
where
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut [PointId], &mut [Distance]) + Sync,
{
    let mut indices = vec![0u32; num_queries * k_eff];
    let mut distances = vec![0.0_f64; num_queries * k_eff];

    #[cfg(feature = "parallel")]
    if num_queries >= PAR_THRESHOLD {
        use rayon::prelude::*;
        indices
            .par_chunks_exact_mut(k_eff)
            .zip(distances.par_chunks_exact_mut(k_eff))
            .enumerate()
            .for_each_init(init, |scratch, (qi, (idx_row, dist_row))| {
                f(scratch, qi, idx_row, dist_row);
            });
        return (indices, distances);
    }

    let mut scratch = init();
    for (qi, (idx_row, dist_row)) in indices
        .chunks_exact_mut(k_eff)
        .zip(distances.chunks_exact_mut(k_eff))
        .enumerate()
    {
        f(&mut scratch, qi, idx_row, dist_row);
    }
    (indices, distances)
}

/// Builds a canonical CSR graph over `0..num_queries`, computing sorted `(dist, id)` rows
/// in parallel when `feature = "parallel"` is enabled and `num_queries >= PAR_THRESHOLD`.
#[inline]
pub(crate) fn build_csr_with_scratch<S, Init, F>(num_queries: usize, init: Init, f: F) -> CsrGraph
where
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut Vec<(Distance, PointId)>) + Sync,
{
    #[cfg(feature = "parallel")]
    if num_queries >= PAR_THRESHOLD {
        use rayon::prelude::*;
        let rows: Vec<Vec<(Distance, PointId)>> = (0..num_queries)
            .into_par_iter()
            .map_init(init, |scratch, qi| {
                let mut hits = Vec::new();
                f(scratch, qi, &mut hits);
                hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                hits
            })
            .collect();
        let total_nnz: usize = rows.iter().map(Vec::len).sum();
        let mut indptr = Vec::with_capacity(num_queries + 1);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut data = Vec::with_capacity(total_nnz);
        indptr.push(0);
        for row in rows {
            for (d, id) in row {
                indices.push(id);
                data.push(d);
            }
            indptr.push(indices.len());
        }
        return CsrGraph {
            indptr,
            indices,
            data,
        };
    }

    let mut indptr = Vec::with_capacity(num_queries + 1);
    indptr.push(0);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    let mut scratch = init();
    let mut hits: Vec<(Distance, PointId)> = Vec::new();
    for qi in 0..num_queries {
        hits.clear();
        f(&mut scratch, qi, &mut hits);
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(d, id) in &hits {
            indices.push(id);
            data.push(d);
        }
        indptr.push(indices.len());
    }
    CsrGraph {
        indptr,
        indices,
        data,
    }
}
