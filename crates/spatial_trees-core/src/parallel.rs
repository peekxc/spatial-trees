//! Optional Rayon parallelism helpers gated behind the `parallel` Cargo feature.
//!
//! When compiled without `parallel` (including `wasm32-unknown-unknown` builds), every
//! helper compiles down to a zero-overhead sequential loop reusing a single scratch buffer.

use crate::types::{CsrGraph, Distance, PointId};

/// Minimum batch size before dispatching work across Rayon worker threads.
#[cfg(feature = "parallel")]
pub(crate) const PAR_THRESHOLD: usize = 256;

/// Number of consecutive query rows grouped per Rayon task to avoid false sharing
/// on adjacent output rows and amortize work-stealing scheduling overhead.
#[cfg(feature = "parallel")]
pub(crate) const PAR_CHUNK: usize = 32;

/// Returns `true` if `spatial_trees-core` was compiled with the `parallel` feature enabled.
#[must_use]
pub const fn has_parallel() -> bool {
    cfg!(feature = "parallel")
}

/// Executes `(a(), b())` in parallel via `rayon::join` when `par` is true and the `parallel`
/// feature is enabled with multiple worker threads, otherwise runs sequentially.
#[inline]
pub(crate) fn join_if<A, B, FA, FB>(par: bool, a: FA, b: FB) -> (A, B)
where
    A: Send,
    B: Send,
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B + Send,
{
    #[cfg(feature = "parallel")]
    if par && rayon::current_num_threads() > 1 {
        return rayon::join(a, b);
    }
    let _ = par;
    (a(), b())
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
        let n_chunks = len.div_ceil(PAR_CHUNK);
        let chunks: Vec<Vec<T>> = (0..n_chunks)
            .into_par_iter()
            .map_init(init, |scratch, chunk_idx| {
                let start = chunk_idx * PAR_CHUNK;
                let end = (start + PAR_CHUNK).min(len);
                let mut out = Vec::with_capacity(end - start);
                for i in start..end {
                    out.push(f(scratch, i));
                }
                out
            })
            .collect();
        let mut flat = Vec::with_capacity(len);
        for chunk in chunks {
            flat.extend(chunk);
        }
        return flat;
    }
    let mut scratch = init();
    (0..len).map(|i| f(&mut scratch, i)).collect()
}

/// Fills caller-provided flat `(num_queries, k_eff)` index and distance buffers in place,
/// chunking rows into cache-line-friendly strips when `feature = "parallel"` is enabled.
#[inline]
pub(crate) fn fill_knn_into_with_scratch<I, S, Init, F>(
    indices: &mut [I],
    distances: &mut [Distance],
    num_queries: usize,
    k_eff: usize,
    init: Init,
    f: F,
) where
    I: Send,
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut [I], &mut [Distance]) + Sync,
{
    debug_assert_eq!(indices.len(), num_queries * k_eff);
    debug_assert_eq!(distances.len(), num_queries * k_eff);
    if num_queries == 0 || k_eff == 0 {
        return;
    }

    #[cfg(feature = "parallel")]
    if num_queries >= PAR_THRESHOLD {
        use rayon::prelude::*;
        let chunk_elems = PAR_CHUNK * k_eff;
        indices
            .par_chunks_mut(chunk_elems)
            .zip(distances.par_chunks_mut(chunk_elems))
            .enumerate()
            .for_each_init(init, |scratch, (chunk_idx, (idx_chunk, dist_chunk))| {
                let base_qi = chunk_idx * PAR_CHUNK;
                for (offset, (idx_row, dist_row)) in idx_chunk
                    .chunks_exact_mut(k_eff)
                    .zip(dist_chunk.chunks_exact_mut(k_eff))
                    .enumerate()
                {
                    f(scratch, base_qi + offset, idx_row, dist_row);
                }
            });
        return;
    }

    let mut scratch = init();
    for (qi, (idx_row, dist_row)) in indices
        .chunks_exact_mut(k_eff)
        .zip(distances.chunks_exact_mut(k_eff))
        .enumerate()
    {
        f(&mut scratch, qi, idx_row, dist_row);
    }
}

/// Fills flat `(num_queries, width)` row output plus a `(num_queries,)` scalar buffer in place,
/// reusing one per-thread scratch state `S`.
#[inline]
pub(crate) fn fill_rows_and_scalar_with_scratch<S, Init, F>(
    rows_out: &mut [f64],
    scalars_out: &mut [f64],
    num_queries: usize,
    width: usize,
    init: Init,
    f: F,
) where
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut [f64]) -> f64 + Sync,
{
    debug_assert_eq!(rows_out.len(), num_queries * width);
    debug_assert_eq!(scalars_out.len(), num_queries);
    if num_queries == 0 {
        return;
    }

    #[cfg(feature = "parallel")]
    if num_queries >= PAR_THRESHOLD {
        use rayon::prelude::*;
        let chunk_elems = PAR_CHUNK * width;
        rows_out
            .par_chunks_mut(chunk_elems)
            .zip(scalars_out.par_chunks_mut(PAR_CHUNK))
            .enumerate()
            .for_each_init(init, |scratch, (chunk_idx, (r_chunk, s_chunk))| {
                let base_qi = chunk_idx * PAR_CHUNK;
                for (offset, (row, s_slot)) in r_chunk
                    .chunks_exact_mut(width)
                    .zip(s_chunk.iter_mut())
                    .enumerate()
                {
                    *s_slot = f(scratch, base_qi + offset, row);
                }
            });
        return;
    }

    let mut scratch = init();
    for (qi, (row, s_slot)) in rows_out
        .chunks_exact_mut(width)
        .zip(scalars_out.iter_mut())
        .enumerate()
    {
        *s_slot = f(&mut scratch, qi, row);
    }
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
    fill_knn_into_with_scratch(&mut indices, &mut distances, num_queries, k_eff, init, f);
    (indices, distances)
}

/// Builds a canonical CSR graph over `0..num_queries`, computing sorted `(dist, id)` rows
/// in cache-friendly chunks when `feature = "parallel"` is enabled.
#[inline]
pub(crate) fn build_csr_with_scratch<S, Init, F>(num_queries: usize, init: Init, f: F) -> CsrGraph
where
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut Vec<(Distance, PointId)>) + Sync,
{
    #[cfg(feature = "parallel")]
    if num_queries >= PAR_THRESHOLD {
        use rayon::prelude::*;
        type CsrChunk = (Vec<usize>, Vec<(Distance, PointId)>);
        let n_chunks = num_queries.div_ceil(PAR_CHUNK);
        // Each chunk accumulates counts and hits into one flat buffer instead of one Vec per query.
        let chunks: Vec<CsrChunk> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || (init(), Vec::<(Distance, PointId)>::new()),
                |(scratch, row_hits), chunk_idx| {
                    let start = chunk_idx * PAR_CHUNK;
                    let end = (start + PAR_CHUNK).min(num_queries);
                    let mut counts = Vec::with_capacity(end - start);
                    let mut chunk_hits = Vec::new();
                    for qi in start..end {
                        row_hits.clear();
                        f(scratch, qi, row_hits);
                        row_hits.sort_unstable_by(|a, b| {
                            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                        });
                        counts.push(row_hits.len());
                        chunk_hits.extend_from_slice(row_hits);
                    }
                    (counts, chunk_hits)
                },
            )
            .collect();

        let total_nnz: usize = chunks.iter().map(|(_, hits)| hits.len()).sum();
        let mut indptr = Vec::with_capacity(num_queries + 1);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut data = Vec::with_capacity(total_nnz);
        indptr.push(0);
        let mut running = 0usize;
        for (counts, chunk_hits) in chunks {
            for c in counts {
                running += c;
                indptr.push(running);
            }
            for (d, id) in chunk_hits {
                indices.push(id);
                data.push(d);
            }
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
