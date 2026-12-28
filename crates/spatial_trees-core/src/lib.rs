//! Pure-Rust spatial and metric indexing kernels for `spatial_trees`.
//!
//! This crate has zero Python/FFI dependencies and compiles cleanly to `wasm32-unknown-unknown`.

pub mod bounds;
pub mod btree;
pub mod covertree;
pub mod dsu;
pub mod dual_tree;
pub mod greedy_tree;
pub mod inspect;
pub mod kdtree;
pub(crate) mod knn_sink;
pub mod metrics;
pub mod nn_descent;
pub mod parallel;
pub mod quadtree;
pub mod segment_tree;
pub mod split_tree;
pub mod tree;
pub mod types;
pub mod veb;
pub mod wspd;

pub use bounds::{Aabb, AabbView, Ball};
pub use btree::{
    BTree, OrderedF64, OrderedIndex, SpatialBTree, hilbert_decode_2d, hilbert_encode_2d,
    morton_decode_2d, morton_decode_3d, morton_encode_2d, morton_encode_3d,
};
pub use covertree::{CoverMetric, CoverNode, CoverTree};
pub use dsu::DisjointSet;
#[cfg(feature = "ndarray")]
pub use dual_tree::prim_mst_coords;
pub use dual_tree::{
    BarnesHutStats, BuiltinScalarKernel, BuiltinVectorKernel, CauchyKernel, CellSummary,
    CentroidSummary, ConstantScalarModel, ConstantVectorModel, DualKernelConfig, DualKernelStats,
    DualKernelSum, DualTreeRule, GaussianKernel, InverseDistanceKernel, InverseSquareKernel,
    KernelSum, LaplaceKernel, LinearScalarModel, LinearVectorModel, LocalModel, LogarithmicKernel,
    Matern32Kernel, MstResult, MutualReachabilityTreeMetric, QuadraticSummary, ScalarCauchyKernel,
    TraversalConfig, TraversalOrder, TraversalStats, build_summaries, dual_tree_knn, dual_tree_mst,
    dual_tree_mst_dfs, dual_tree_mst_with_metric, dual_tree_mutual_reachability_mst,
    dual_tree_mutual_reachability_mst_dfs, dual_tree_radius, evaluate_barnes_hut, evaluate_direct,
    evaluate_dual_kernel_sum, evaluate_dual_kernel_sum_dfs, prim_mst_flat, prim_mst_precomputed,
    traverse_dual, traverse_dual_dfs,
};
#[cfg(feature = "ndarray")]
pub use greedy_tree::compute_greedy_permutation_with_options;
pub use greedy_tree::{
    GreedyBuildOptions, GreedyMethod, GreedyMetric, GreedyNode, GreedyPermutation, GreedyTree,
};
pub use inspect::{
    BTreeStructure, CoverTreeStructure, GreedyTreeStructure, IntervalTreeStructure,
    KdTreeStructure, QuadTreeStructure, SegmentTreeStructure, SplitTreeStructure,
};
pub use kdtree::{CompactKernel, KdNode, KdTree, SplitRule};
pub use metrics::{
    Angular, Canberra, Chebyshev, Euclidean, GeneralMetric, Hamming, Haversine, Hellinger, Jaccard,
    JensenShannon, LpMetric, Manhattan, Metric, Minkowski, Precomputed,
};
pub use nn_descent::{NNDescent, NNDescentConfig, NNDescentStats, NNDescentStructure};
pub use parallel::has_parallel;
pub use quadtree::{BBox2D, QuadNode, QuadTree};
pub use segment_tree::{
    IntervalBoundary, IntervalIndex, IntervalTree, Monoid, MonoidSegmentTree, RangeAggregate,
    SegmentOp, SegmentTree, SegmentValue, union_area_2d, union_perimeter_2d,
};
pub use split_tree::{SplitNode, SplitTree};
pub use tree::{BaseTreeMetric, MetricTree, TreeMetric};
pub use types::{CsrGraph, Distance, FlatMatrix, KnnResult, NULL_NODE, NodeId, PointId, TreeError};
pub use veb::{TreeLayout, compute_bfs_order, compute_veb_order};
pub use wspd::{DiameterResult, MstMethod, SpannerMethod, SpannerResult, Wspd, WspdTree};

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::*;

    /// Deterministic xorshift64 PRNG so core tests stay WASM-clean with zero extra dependencies.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
        }

        fn uniform_matrix(&mut self, n: usize, d: usize) -> Array2<f64> {
            let data: Vec<f64> = (0..n * d).map(|_| self.next_f64() * 20.0 - 10.0).collect();
            Array2::from_shape_vec((n, d), data).expect("valid shape")
        }
    }

    fn row_slice(mat: &Array2<f64>, i: usize) -> &[f64] {
        let d = mat.ncols();
        &mat.as_slice().expect("contiguous")[i * d..(i + 1) * d]
    }

    fn brute_knn<M: Metric>(
        refs: &Array2<f64>,
        queries: &Array2<f64>,
        k: usize,
        metric: &M,
    ) -> KnnResult {
        let n = refs.nrows();
        let m = queries.nrows();
        let k_eff = k.min(n);
        let mut indices = Vec::with_capacity(m * k_eff);
        let mut distances = Vec::with_capacity(m * k_eff);
        for qi in 0..m {
            let q_slice = row_slice(queries, qi);
            let mut pairs: Vec<(f64, PointId)> = (0..n)
                .map(|ri| (metric.distance(q_slice, row_slice(refs, ri)), ri as PointId))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(dist, id) in pairs.iter().take(k_eff) {
                indices.push(id);
                distances.push(dist);
            }
        }
        KnnResult {
            num_queries: m,
            k: k_eff,
            indices,
            distances,
        }
    }

    fn brute_radius<M: Metric>(
        refs: &Array2<f64>,
        queries: &Array2<f64>,
        radius: f64,
        metric: &M,
    ) -> CsrGraph {
        let n = refs.nrows();
        let m = queries.nrows();
        let mut indptr = Vec::with_capacity(m + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for qi in 0..m {
            let q_slice = row_slice(queries, qi);
            let mut hits: Vec<(f64, PointId)> = (0..n)
                .filter_map(|ri| {
                    let d = metric.distance(q_slice, row_slice(refs, ri));
                    (d <= radius).then_some((d, ri as PointId))
                })
                .collect();
            hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (d, id) in hits {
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

    #[test]
    fn metric_axioms_and_aabb_bounds_soundness() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let pts = rng.uniform_matrix(30, 4);
        let lp_metrics = [
            LpMetric::Euclidean,
            LpMetric::Manhattan,
            LpMetric::Chebyshev,
            LpMetric::Minkowski(Minkowski::new(3.0).expect("valid p")),
        ];

        for metric in lp_metrics {
            let mut box_a = Aabb::empty(4);
            let mut box_b = Aabb::empty(4);
            for i in 0..15 {
                box_a.include_point(row_slice(&pts, i));
            }
            for i in 15..30 {
                box_b.include_point(row_slice(&pts, i));
            }
            let min_ab = metric.min_dist_aabb_aabb(box_a.as_view(), box_b.as_view());
            let max_ab = metric.max_dist_aabb_aabb(box_a.as_view(), box_b.as_view());
            assert!(min_ab <= max_ab + 1e-12);

            for i in 0..15 {
                let x = row_slice(&pts, i);
                assert!(box_a.as_view().contains(x));
                let min_xb = metric.min_dist_point_aabb(x, box_b.as_view());
                let max_xb = metric.max_dist_point_aabb(x, box_b.as_view());
                for j in 15..30 {
                    let y = row_slice(&pts, j);
                    let d = metric.distance(x, y);
                    assert!(d + 1e-12 >= min_ab && d <= max_ab + 1e-12);
                    assert!(d + 1e-12 >= min_xb && d <= max_xb + 1e-12);
                    assert!((d - metric.distance(y, x)).abs() <= 1e-12);
                }
            }
        }

        // Verify Angular triangle inequality and Precomputed/MutualReachability basics.
        for i in 0..10 {
            let a = row_slice(&pts, i);
            let b = row_slice(&pts, i + 1);
            let c = row_slice(&pts, i + 2);
            assert!(
                Angular.distance(a, c) <= Angular.distance(a, b) + Angular.distance(b, c) + 1e-12
            );
        }
        assert_eq!(Angular.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);

        let pre = Precomputed::from_condensed(3, vec![1.0, 2.5, 1.5]).expect("valid");
        assert_eq!(pre.distance_ids(0, 2), 2.5);
        assert_eq!(pre.distance_ids(2, 0), 2.5);
        assert_eq!(pre.distance_ids(1, 1), 0.0);
    }

    #[test]
    fn disjoint_set_invariants() {
        let mut dsu = DisjointSet::new(6);
        assert_eq!(dsu.num_components(), 6);
        assert!(dsu.union(0, 1));
        assert!(dsu.union(1, 2));
        assert!(!dsu.union(0, 2));
        assert_eq!(dsu.num_components(), 4);
        assert!(dsu.connected(0, 2));
        assert_eq!(dsu.component_size(2), 3);
        dsu.reset();
        assert_eq!(dsu.num_components(), 6);
        assert!(!dsu.connected(0, 2));
    }

    #[test]
    fn kdtree_matches_brute_force_across_metrics_dims_and_splits() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0u64);
        let metrics = [
            LpMetric::Euclidean,
            LpMetric::Manhattan,
            LpMetric::Chebyshev,
            LpMetric::Minkowski(Minkowski::new(3.0).expect("valid p")),
        ];
        let splits = [SplitRule::SlidingMidpoint, SplitRule::Median];

        for &dim in &[1usize, 2, 3, 8] {
            let refs = rng.uniform_matrix(120, dim);
            let queries = rng.uniform_matrix(35, dim);
            for metric in metrics {
                let expected_knn = brute_knn(&refs, &queries, 7, &metric);
                let radius = if dim == 1 { 2.5 } else { 7.5 };
                let expected_rad = brute_radius(&refs, &queries, radius, &metric);

                for split in splits {
                    for &leaf_size in &[1usize, 8, 32] {
                        let tree = KdTree::build(refs.view(), metric, leaf_size, split)
                            .expect("tree build");
                        let got_knn = tree.query_knn(queries.view(), 7).expect("knn");
                        assert_eq!(got_knn.k, expected_knn.k);
                        for (g, e) in got_knn.distances.iter().zip(expected_knn.distances.iter()) {
                            assert!((g - e).abs() <= 1e-11, "knn dist mismatch: {g} vs {e}");
                        }
                        assert_eq!(got_knn.indices, expected_knn.indices);

                        let got_rad = tree.query_radius(queries.view(), radius).expect("radius");
                        assert_eq!(got_rad.indptr, expected_rad.indptr);
                        assert_eq!(got_rad.indices, expected_rad.indices);
                        for (g, e) in got_rad.data.iter().zip(expected_rad.data.iter()) {
                            assert!((g - e).abs() <= 1e-11, "radius dist mismatch: {g} vs {e}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn kdtree_handles_degenerate_and_boundary_inputs() {
        let queries = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 5.0, 5.0]).expect("shape");

        // Empty dataset (n = 0).
        let empty = Array2::<f64>::zeros((0, 2));
        let empty_tree = KdTree::build(
            empty.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("empty build");
        assert_eq!(empty_tree.root(), NULL_NODE);
        assert_eq!(empty_tree.query_knn(queries.view(), 3).expect("knn").k, 0);
        assert_eq!(
            empty_tree
                .query_radius(queries.view(), 1.0)
                .expect("radius")
                .nnz(),
            0
        );

        // Singleton (n = 1) with k > n.
        let single = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).expect("shape");
        let single_tree =
            KdTree::build(single.view(), LpMetric::Euclidean, 4, SplitRule::Median).expect("build");
        let knn = single_tree.query_knn(queries.view(), 5).expect("knn");
        assert_eq!(knn.k, 1);
        assert_eq!(knn.indices, vec![0, 0]);

        // All identical points (n = 25) and r = 0 / r = inf.
        let dup = Array2::from_elem((25, 2), 3.0);
        let dup_tree = KdTree::build(
            dup.view(),
            LpMetric::Euclidean,
            4,
            SplitRule::SlidingMidpoint,
        )
        .expect("dup build");
        assert_eq!(dup_tree.num_nodes(), 1);
        let q_dup = Array2::from_shape_vec((1, 2), vec![3.0, 3.0]).expect("shape");
        let rad0 = dup_tree.query_radius(q_dup.view(), 0.0).expect("r=0");
        assert_eq!(rad0.nnz(), 25);
        let rad_inf = dup_tree
            .query_radius(queries.view(), f64::INFINITY)
            .expect("r=inf");
        assert_eq!(rad_inf.nnz(), 50);

        // Collinear points along a diagonal line.
        let mut col_data = Vec::with_capacity(40);
        for i in 0..20 {
            col_data.push(i as f64);
            col_data.push(2.0 * i as f64);
        }
        let col = Array2::from_shape_vec((20, 2), col_data).expect("shape");
        let col_tree = KdTree::build(
            col.view(),
            LpMetric::Euclidean,
            3,
            SplitRule::SlidingMidpoint,
        )
        .expect("collinear");
        let expected = brute_knn(&col, &queries, 4, &LpMetric::Euclidean);
        let got = col_tree.query_knn(queries.view(), 4).expect("knn");
        assert_eq!(got.indices, expected.indices);
    }

    fn brute_kruskal<M: Metric>(
        pts: &Array2<f64>,
        metric: &M,
        core_distances: Option<&[f64]>,
    ) -> (Vec<[PointId; 2]>, Vec<f64>) {
        let n = pts.nrows();
        let mut all_edges = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        for i in 0..n {
            let pi = row_slice(pts, i);
            for j in (i + 1)..n {
                let mut d = metric.distance(pi, row_slice(pts, j));
                if let Some(cores) = core_distances {
                    d = d.max(cores[i]).max(cores[j]);
                }
                all_edges.push((d, i as PointId, j as PointId));
            }
        }
        all_edges.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut dsu = DisjointSet::new(n);
        let mut edges = Vec::with_capacity(n.saturating_sub(1));
        let mut weights = Vec::with_capacity(n.saturating_sub(1));
        for (w, u, v) in all_edges {
            if dsu.union(u, v) {
                edges.push([u, v]);
                weights.push(w);
            }
        }
        (edges, weights)
    }

    #[test]
    fn dual_tree_knn_and_radius_match_oracle_and_prune() {
        let mut rng = Rng(0xABCD_EF01_2345_6789u64);
        let refs = rng.uniform_matrix(120, 3);
        let queries = rng.uniform_matrix(60, 3);
        let r_tree = KdTree::build(
            refs.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("r_tree");
        let q_tree = KdTree::build(
            queries.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("q_tree");

        let expected_knn = brute_knn(&refs, &queries, 5, &LpMetric::Euclidean);
        let expected_rad = brute_radius(&refs, &queries, 4.5, &LpMetric::Euclidean);

        let unpruned_cfg = TraversalConfig {
            order: TraversalOrder::DepthFirst,
            pruning: false,
            ..TraversalConfig::default()
        };
        let (unpruned_knn, unpruned_knn_stats) =
            dual_tree_knn(&q_tree, &r_tree, 5, unpruned_cfg).expect("unpruned knn");
        let (unpruned_rad, unpruned_rad_stats) =
            dual_tree_radius(&q_tree, &r_tree, 4.5, unpruned_cfg).expect("unpruned rad");
        assert_eq!(unpruned_knn.indices, expected_knn.indices);
        assert_eq!(unpruned_rad.indices, expected_rad.indices);

        for order in [
            TraversalOrder::DepthFirst,
            TraversalOrder::BestFirst,
            TraversalOrder::BreadthFirst,
        ] {
            let cfg = TraversalConfig {
                order,
                pruning: true,
                ..TraversalConfig::default()
            };
            let (got_knn, knn_stats) = dual_tree_knn(&q_tree, &r_tree, 5, cfg).expect("dual knn");
            assert_eq!(got_knn.indices, expected_knn.indices);
            for (g, e) in got_knn.distances.iter().zip(expected_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-11);
            }
            assert!(knn_stats.base_cases < unpruned_knn_stats.base_cases);

            let (got_rad, rad_stats) =
                dual_tree_radius(&q_tree, &r_tree, 4.5, cfg).expect("dual rad");
            assert_eq!(got_rad.indptr, expected_rad.indptr);
            assert_eq!(got_rad.indices, expected_rad.indices);
            assert!(rad_stats.base_cases < unpruned_rad_stats.base_cases);
        }

        // Monochromatic exclude_self = true check.
        let mono_cfg = TraversalConfig {
            order: TraversalOrder::BestFirst,
            exclude_self: true,
            ..TraversalConfig::default()
        };
        let (mono_knn, _) = dual_tree_knn(&r_tree, &r_tree, 3, mono_cfg).expect("mono knn");
        assert_eq!(mono_knn.k, 3);
        for i in 0..refs.nrows() {
            let row = &mono_knn.indices[i * 3..(i + 1) * 3];
            assert!(!row.contains(&(i as PointId)));
        }
    }

    #[test]
    fn dual_tree_boruvka_emst_and_mutual_reachability_match_kruskal() {
        let mut rng = Rng(0x0F1E_2D3C_4B5A_6978u64);
        // Build 3 well-separated clusters so pruning is substantial.
        let mut data = Vec::with_capacity(150 * 2);
        for c in 0..3 {
            let ox = (c as f64) * 30.0;
            for _ in 0..50 {
                data.push(ox + rng.next_f64() * 2.0);
                data.push(rng.next_f64() * 2.0);
            }
        }
        let pts = Array2::from_shape_vec((150, 2), data).expect("shape");

        for metric in [
            LpMetric::Euclidean,
            LpMetric::Manhattan,
            LpMetric::Chebyshev,
        ] {
            let tree =
                KdTree::build(pts.view(), metric, 8, SplitRule::SlidingMidpoint).expect("build");
            let (_, oracle_w) = brute_kruskal(&pts, &metric, None);
            let oracle_total: f64 = oracle_w.iter().sum();

            let unpruned = dual_tree_mst(
                &tree,
                TraversalConfig {
                    pruning: false,
                    ..TraversalConfig::default()
                },
            )
            .expect("unpruned emst");
            let pruned = dual_tree_mst(&tree, TraversalConfig::default()).expect("pruned emst");

            assert_eq!(pruned.edges.len(), pts.nrows() - 1);
            assert!((pruned.total_weight() - oracle_total).abs() <= 1e-10);
            assert!((unpruned.total_weight() - oracle_total).abs() <= 1e-10);
            assert!(pruned.stats.base_cases < unpruned.stats.base_cases);

            // Verify single connected acyclic spanning tree.
            let mut dsu = DisjointSet::new(pts.nrows());
            for &[u, v] in &pruned.edges {
                assert!(dsu.union(u, v), "EMST contains a cycle");
            }
            assert_eq!(dsu.num_components(), 1);
        }

        // Verify Mutual-Reachability EMST against explicit Kruskal oracle.
        let tree = KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("build");
        let (knn5, _) = dual_tree_knn(
            &tree,
            &tree,
            5,
            TraversalConfig {
                exclude_self: false,
                ..TraversalConfig::default()
            },
        )
        .expect("core knn");
        let cores: Vec<f64> = (0..pts.nrows())
            .map(|i| knn5.distances[i * 5 + 4])
            .collect();
        let (_, oracle_mr_w) = brute_kruskal(&pts, &LpMetric::Euclidean, Some(&cores));
        let oracle_mr_total: f64 = oracle_mr_w.iter().sum();
        let mr_emst = dual_tree_mutual_reachability_mst(&tree, &cores, TraversalConfig::default())
            .expect("mr emst");
        assert_eq!(mr_emst.edges.len(), pts.nrows() - 1);
        assert!((mr_emst.total_weight() - oracle_mr_total).abs() <= 1e-10);
    }

    #[test]
    fn covertree_invariants_queries_and_emst_across_metrics() {
        let mut rng = Rng(0x55AA_33CC_11EE_7799u64);
        let refs = rng.uniform_matrix(100, 4);
        let queries = rng.uniform_matrix(25, 4);

        let coord_metrics = [
            CoverMetric::Euclidean,
            CoverMetric::Manhattan,
            CoverMetric::Chebyshev,
            CoverMetric::Minkowski(Minkowski::new(3.0).expect("p")),
            CoverMetric::Cosine,
        ];

        for &base in &[1.3_f64, 2.0_f64] {
            for metric in &coord_metrics {
                let tree = CoverTree::build(refs.view(), metric.clone(), base).expect("build");
                tree.verify_invariants().expect("invariants");

                // Verify single-tree kNN & radius against exact metric distances.
                let got_knn = tree.query_knn(queries.view(), 5).expect("knn");
                let radius = if matches!(metric, CoverMetric::Cosine) {
                    1.0
                } else {
                    8.0
                };
                let got_rad = tree.query_radius(queries.view(), radius).expect("radius");
                for qi in 0..queries.nrows() {
                    let q = row_slice(&queries, qi);
                    let mut pairs: Vec<(f64, PointId)> = (0..refs.nrows())
                        .map(|ri| (tree.distance_to_point(ri as PointId, q), ri as PointId))
                        .collect();
                    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    for j in 0..5 {
                        assert!(
                            (got_knn.distances[qi * 5 + j] - pairs[j].0).abs() <= 1e-10,
                            "covertree knn mismatch"
                        );
                    }
                    let exp_hits: Vec<PointId> = pairs
                        .iter()
                        .filter(|&&(d, _)| d <= radius)
                        .map(|&(_, id)| id)
                        .collect();
                    let row_slice_ids =
                        &got_rad.indices[got_rad.indptr[qi]..got_rad.indptr[qi + 1]];
                    assert_eq!(row_slice_ids, exp_hits.as_slice());
                }

                // Verify dual-tree EMST on CoverTree matches Kruskal oracle.
                let ct_emst = dual_tree_mst(&tree, TraversalConfig::default()).expect("ct emst");
                let mut all_edges = Vec::new();
                for i in 0..refs.nrows() {
                    for j in (i + 1)..refs.nrows() {
                        all_edges.push((
                            tree.distance_ids(i as PointId, j as PointId),
                            i as PointId,
                            j as PointId,
                        ));
                    }
                }
                all_edges.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut dsu = DisjointSet::new(refs.nrows());
                let mut oracle_w = 0.0_f64;
                for (w, u, v) in all_edges {
                    if dsu.union(u, v) {
                        oracle_w += w;
                    }
                }
                assert_eq!(ct_emst.edges.len(), refs.nrows() - 1);
                assert!((ct_emst.total_weight() - oracle_w).abs() <= 1e-9);
            }
        }

        // Precomputed metric space + dual-tree kNN, radius, and EMST.
        let n_pre = 45usize;
        let pts_pre = rng.uniform_matrix(n_pre, 3);
        let mut sq = vec![0.0_f64; n_pre * n_pre];
        for i in 0..n_pre {
            for j in 0..n_pre {
                sq[i * n_pre + j] =
                    Euclidean.distance(row_slice(&pts_pre, i), row_slice(&pts_pre, j));
            }
        }
        let pre = Precomputed::from_square(n_pre, &sq).expect("pre");
        let pre_tree = CoverTree::from_precomputed(pre, 1.3).expect("pre tree");
        pre_tree.verify_invariants().expect("pre invariants");
        let (pre_knn, _) = dual_tree_knn(
            &pre_tree,
            &pre_tree,
            4,
            TraversalConfig {
                exclude_self: true,
                ..TraversalConfig::default()
            },
        )
        .expect("pre dual knn");
        assert_eq!(pre_knn.k, 4);
        let pre_emst = dual_tree_mst(&pre_tree, TraversalConfig::default()).expect("pre emst");
        let (_, kruskal_w) = brute_kruskal(&pts_pre, &Euclidean, None);
        assert!((pre_emst.total_weight() - kruskal_w.iter().sum::<f64>()).abs() <= 1e-9);
    }

    #[test]
    fn covertree_dynamic_insert_remove_and_degeneracies() {
        let mut rng = Rng(0x9988_7766_5544_3322u64);
        let init = rng.uniform_matrix(30, 3);
        let mut tree = CoverTree::build(init.view(), CoverMetric::Euclidean, 1.3).expect("build");
        let mut live: Vec<Vec<f64>> = (0..30).map(|i| row_slice(&init, i).to_vec()).collect();

        // Insert 20 dynamic points including an exact duplicate and a far outlier.
        for step in 0..20 {
            let pt = if step == 5 {
                live[0].clone()
            } else if step == 10 {
                vec![500.0, -500.0, 250.0]
            } else {
                vec![
                    rng.next_f64() * 20.0 - 10.0,
                    rng.next_f64() * 20.0 - 10.0,
                    rng.next_f64() * 20.0 - 10.0,
                ]
            };
            let row = Array2::from_shape_vec((1, 3), pt.clone()).expect("row");
            let assigned = tree.insert(row.view()).expect("insert")[0];
            assert_eq!(assigned as usize, live.len());
            live.push(pt);
            tree.verify_invariants().expect("invariants after insert");
        }

        // Remove 15 points (including root index 0, duplicates, and interior nodes).
        for &rm_idx in &[0usize, 4, 0, 12, 7, 25, 1, 9, 3, 18, 0, 5, 2, 11, 6] {
            tree.remove(&[rm_idx as PointId]).expect("remove");
            live.remove(rm_idx);
            assert_eq!(tree.num_points(), live.len());
            tree.verify_invariants().expect("invariants after remove");
        }

        // Verify exact kNN on remaining dynamic points against brute force.
        let flat: Vec<f64> = live.iter().flatten().copied().collect();
        let live_arr = Array2::from_shape_vec((live.len(), 3), flat).expect("shape");
        let queries = rng.uniform_matrix(15, 3);
        let exp = brute_knn(&live_arr, &queries, 5, &Euclidean);
        let got = tree.query_knn(queries.view(), 5).expect("knn");
        assert_eq!(got.indices, exp.indices);
        for (g, e) in got.distances.iter().zip(exp.distances.iter()) {
            assert!((g - e).abs() <= 1e-11);
        }

        // Degenerate empty, singleton, and all-identical trees.
        let empty = Array2::<f64>::zeros((0, 2));
        let empty_ct = CoverTree::build(empty.view(), CoverMetric::Euclidean, 1.3).expect("empty");
        assert_eq!(empty_ct.root(), NULL_NODE);
        let dup = Array2::from_elem((18, 2), 4.2);
        let dup_ct = CoverTree::build(dup.view(), CoverMetric::Euclidean, 1.3).expect("dup");
        dup_ct.verify_invariants().expect("dup invariants");
        assert_eq!(dup_ct.num_logical_nodes(), 1);
    }

    #[test]
    fn prim_reference_matches_dual_tree_boruvka() {
        let mut rng = Rng(0x1357_2468_ACE0_BDF1u64);
        let pts = rng.uniform_matrix(90, 3);
        let tree = KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("build");
        let dt = dual_tree_mst(&tree, TraversalConfig::default()).expect("dt emst");
        let prim_on_demand = prim_mst_coords(pts.view(), &Euclidean).expect("prim coords");

        let n = pts.nrows();
        let mut sq = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                sq[i * n + j] = Euclidean.distance(row_slice(&pts, i), row_slice(&pts, j));
            }
        }
        let pre = Precomputed::from_square(n, &sq).expect("pre");
        let prim_pre = prim_mst_precomputed(&pre);

        assert_eq!(prim_on_demand.edges.len(), n - 1);
        assert_eq!(prim_pre.edges.len(), n - 1);
        assert!((prim_on_demand.total_weight() - dt.total_weight()).abs() <= 1e-10);
        assert!((prim_pre.total_weight() - dt.total_weight()).abs() <= 1e-10);
    }

    #[test]
    fn quadtree_spatial_queries_and_emst_match_oracles() {
        let mut rng = Rng(0x2468_1357_9BDF_0246u64);
        let refs = rng.uniform_matrix(120, 2);
        let queries = rng.uniform_matrix(30, 2);
        let tree = QuadTree::build(refs.view(), None, 8, 24).expect("quad build");

        // Exact k-NN and radius queries.
        let exp_knn = brute_knn(&refs, &queries, 6, &Euclidean);
        let got_knn = tree.query_knn(queries.view(), 6).expect("knn");
        assert_eq!(got_knn.indices, exp_knn.indices);
        for (g, e) in got_knn.distances.iter().zip(exp_knn.distances.iter()) {
            assert!((g - e).abs() <= 1e-11);
        }

        let exp_rad = brute_radius(&refs, &queries, 4.0, &Euclidean);
        let got_rad = tree.query_radius(queries.view(), 4.0).expect("radius");
        assert_eq!(got_rad.indptr, exp_rad.indptr);
        assert_eq!(got_rad.indices, exp_rad.indices);

        // Exact box query.
        let (bmin, bmax) = ([-3.5, -2.0], [4.0, 5.5]);
        let got_box = tree.query_box(bmin, bmax).expect("box");
        let exp_box: Vec<PointId> = (0..refs.nrows())
            .filter(|&i| {
                let p = row_slice(&refs, i);
                p[0] >= bmin[0] && p[0] <= bmax[0] && p[1] >= bmin[1] && p[1] <= bmax[1]
            })
            .map(|i| i as PointId)
            .collect();
        assert_eq!(got_box, exp_box);

        // Dual-tree EMST on QuadTree matches Prim oracle.
        let qt_emst = dual_tree_mst(&tree, TraversalConfig::default()).expect("qt emst");
        let prim = prim_mst_coords(refs.view(), &Euclidean).expect("prim");
        assert!((qt_emst.total_weight() - prim.total_weight()).abs() <= 1e-10);

        // Degenerates: empty, singleton, and coincident points capped by max_depth.
        let empty = Array2::<f64>::zeros((0, 2));
        let empty_qt = QuadTree::build(empty.view(), None, 4, 16).expect("empty");
        assert_eq!(empty_qt.root(), NULL_NODE);
        let dup = Array2::from_elem((20, 2), 2.5);
        let dup_qt = QuadTree::build(dup.view(), None, 2, 8).expect("dup");
        assert_eq!(dup_qt.num_nodes(), 1);
    }

    #[test]
    fn barnes_hut_generic_summaries_converge_and_order2_beats_order0() {
        let mut rng = Rng(0x7777_8888_9999_AAAAu64);
        let n = 140usize;
        let pts = rng.uniform_matrix(n, 2);
        let weights: Vec<f64> = (0..n).map(|_| 0.5 + rng.next_f64() * 2.0).collect();
        let tree = QuadTree::build(pts.view(), Some(&weights), 4, 24).expect("build");
        let targets: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let r = row_slice(&pts, i);
                [r[0], r[1]]
            })
            .collect();
        let self_ids: Vec<PointId> = (0..n as PointId).collect();

        fn rel_l2_vec(approx: &[[f64; 2]], exact: &[[f64; 2]]) -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (a, e) in approx.iter().zip(exact.iter()) {
                num += (a[0] - e[0]).powi(2) + (a[1] - e[1]).powi(2);
                den += e[0] * e[0] + e[1] * e[1];
            }
            (num / den).sqrt()
        }

        fn rel_l2_scalar(approx: &[f64], exact: &[f64]) -> f64 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&a, &e) in approx.iter().zip(exact.iter()) {
                num += (a - e).powi(2);
                den += e * e;
            }
            (num / den).sqrt()
        }

        // 1. InverseSquareKernel: exact at theta=0, monotonic convergence, order-2 < order-0 error.
        let k_inv2 = InverseSquareKernel::new(0.25);
        let exact_inv2 = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv2,
            Some(&self_ids),
        )
        .expect("direct");
        let mut prev_err = f64::INFINITY;
        for &theta in &[0.9, 0.5, 0.25, 0.0] {
            let (ord0, _) = evaluate_barnes_hut::<CentroidSummary, _>(
                &tree,
                &weights,
                &targets,
                &k_inv2,
                theta,
                Some(&self_ids),
            )
            .expect("order0");
            let err = rel_l2_vec(&ord0, &exact_inv2);
            assert!(
                err <= prev_err + 1e-12,
                "non-monotonic error at theta={theta}: {err} > {prev_err}"
            );
            prev_err = err;
            if theta == 0.0 {
                assert!(err <= 1e-12);
            }
        }
        let (ord0_05, stats_05) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv2,
            0.5,
            Some(&self_ids),
        )
        .expect("order0 0.5");
        let (ord2_05, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv2,
            0.5,
            Some(&self_ids),
        )
        .expect("order2 0.5");
        assert!(stats_05.far_field_evals > 0);
        assert!(rel_l2_vec(&ord2_05, &exact_inv2) < rel_l2_vec(&ord0_05, &exact_inv2));

        // 2. InverseDistanceKernel, CauchyKernel, GaussianKernel, LogarithmicKernel: order-2 < order-0.
        let k_inv1 = InverseDistanceKernel::new(0.25);
        let exact_inv1 = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv1,
            Some(&self_ids),
        )
        .expect("direct");
        let (m1, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv1,
            0.5,
            Some(&self_ids),
        )
        .expect("m");
        let (q1, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_inv1,
            0.5,
            Some(&self_ids),
        )
        .expect("q");
        assert!(rel_l2_vec(&q1, &exact_inv1) < rel_l2_vec(&m1, &exact_inv1));

        let k_cauchy = CauchyKernel::new(1.5);
        let exact_cauchy = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_cauchy,
            Some(&self_ids),
        )
        .expect("direct");
        let (mc, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_cauchy,
            0.5,
            Some(&self_ids),
        )
        .expect("m");
        let (qc, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_cauchy,
            0.5,
            Some(&self_ids),
        )
        .expect("q");
        assert!(rel_l2_vec(&qc, &exact_cauchy) < rel_l2_vec(&mc, &exact_cauchy));

        let k_gauss = GaussianKernel::new(3.0);
        let exact_gauss =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_gauss, None)
                .expect("direct");
        let (mg, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree, &weights, &targets, &k_gauss, 0.4, None,
        )
        .expect("m");
        let (qg, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree, &weights, &targets, &k_gauss, 0.4, None,
        )
        .expect("q");
        assert!(rel_l2_scalar(&qg, &exact_gauss) < rel_l2_scalar(&mg, &exact_gauss));

        let k_log = LogarithmicKernel::new(0.25);
        let exact_log = evaluate_direct::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_log,
            Some(&self_ids),
        )
        .expect("direct");
        let (ml, _) = evaluate_barnes_hut::<CentroidSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_log,
            0.5,
            Some(&self_ids),
        )
        .expect("m");
        let (ql, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree,
            &weights,
            &targets,
            &k_log,
            0.5,
            Some(&self_ids),
        )
        .expect("q");
        assert!(rel_l2_scalar(&ql, &exact_log) < rel_l2_scalar(&ml, &exact_log));

        let k_lap = LaplaceKernel::new(3.0);
        let exact_lap =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_lap, None)
                .expect("direct");
        let (mlap, _) =
            evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &targets, &k_lap, 0.4, None)
                .expect("m");
        let (qlap, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree, &weights, &targets, &k_lap, 0.4, None,
        )
        .expect("q");
        assert!(rel_l2_scalar(&qlap, &exact_lap) < rel_l2_scalar(&mlap, &exact_lap));

        let k_sc = ScalarCauchyKernel::new(2.5);
        let exact_sc =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_sc, None)
                .expect("direct");
        let (msc, _) =
            evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &targets, &k_sc, 0.4, None)
                .expect("m");
        let (qsc, _) =
            evaluate_barnes_hut::<QuadraticSummary, _>(&tree, &weights, &targets, &k_sc, 0.4, None)
                .expect("q");
        assert!(rel_l2_scalar(&qsc, &exact_sc) < rel_l2_scalar(&msc, &exact_sc));

        let k_m32 = Matern32Kernel::new(3.0);
        let exact_m32 =
            evaluate_direct::<CentroidSummary, _>(&tree, &weights, &targets, &k_m32, None)
                .expect("direct");
        let (mm32, _) =
            evaluate_barnes_hut::<CentroidSummary, _>(&tree, &weights, &targets, &k_m32, 0.4, None)
                .expect("m");
        let (qm32, _) = evaluate_barnes_hut::<QuadraticSummary, _>(
            &tree, &weights, &targets, &k_m32, 0.4, None,
        )
        .expect("q");
        assert!(rel_l2_scalar(&qm32, &exact_m32) < rel_l2_scalar(&mm32, &exact_m32));
    }

    #[test]
    fn segment_tree_lazy_updates_and_interval_tree_match_naive_oracles() {
        let mut rng = Rng(0xA1B2_C3D4_E5F6_0718u64);
        let ops = [
            SegmentOp::Sum,
            SegmentOp::Min,
            SegmentOp::Max,
            SegmentOp::ArgMin,
            SegmentOp::ArgMax,
        ];

        for &n in &[1usize, 7, 16, 37] {
            let init: Vec<f64> = (0..n).map(|_| rng.next_f64() * 20.0 - 10.0).collect();
            for op in ops {
                let mut arr = init.clone();
                let mut seg = SegmentTree::build(&arr, op).expect("build");

                // Execute 120 interleaved point updates, range_add, range_assign, and range queries.
                for step in 0..120 {
                    let a = (rng.next_u64() as usize) % n;
                    let b = (rng.next_u64() as usize) % n;
                    let (l, r) = (a.min(b), a.max(b) + 1);
                    match step % 4 {
                        0 => {
                            let val = (rng.next_f64() * 10.0 - 5.0).round();
                            arr[a] = val;
                            seg.update_point(a, val).expect("update_point");
                        }
                        1 => {
                            let delta = (rng.next_f64() * 6.0 - 3.0).round();
                            for v in &mut arr[l..r] {
                                *v += delta;
                            }
                            seg.range_add(l, r, delta).expect("range_add");
                        }
                        2 => {
                            let val = (rng.next_f64() * 10.0 - 5.0).round();
                            for v in &mut arr[l..r] {
                                *v = val;
                            }
                            seg.range_assign(l, r, val).expect("range_assign");
                        }
                        _ => {
                            let got = seg.query(l, r).expect("query");
                            let slice = &arr[l..r];
                            match op {
                                SegmentOp::Sum => {
                                    let exp: f64 = slice.iter().sum();
                                    assert!((got.value - exp).abs() <= 1e-9);
                                    assert_eq!(got.index, None);
                                }
                                SegmentOp::Min => {
                                    let exp = slice.iter().copied().fold(f64::INFINITY, f64::min);
                                    assert!((got.value - exp).abs() <= 1e-9);
                                }
                                SegmentOp::Max => {
                                    let exp =
                                        slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    assert!((got.value - exp).abs() <= 1e-9);
                                }
                                SegmentOp::ArgMin => {
                                    let (ei, ev) = slice.iter().enumerate().fold(
                                        (0usize, f64::INFINITY),
                                        |(bi, bv), (i, &v)| {
                                            if v < bv { (i, v) } else { (bi, bv) }
                                        },
                                    );
                                    assert!((got.value - ev).abs() <= 1e-9);
                                    assert_eq!(got.index, Some((l + ei) as u32));
                                }
                                SegmentOp::ArgMax => {
                                    let (ei, ev) = slice.iter().enumerate().fold(
                                        (0usize, f64::NEG_INFINITY),
                                        |(bi, bv), (i, &v)| {
                                            if v > bv { (i, v) } else { (bi, bv) }
                                        },
                                    );
                                    assert!((got.value - ev).abs() <= 1e-9);
                                    assert_eq!(got.index, Some((l + ei) as u32));
                                }
                            }
                        }
                    }
                }
                let mat = seg.to_vec();
                for (g, e) in mat.iter().zip(arr.iter()) {
                    assert!((g - e).abs() <= 1e-9);
                }
            }
        }

        // Generic MonoidSegmentTree sanity check (XOR monoid).
        #[derive(Clone, Copy)]
        struct XorMonoid(u64);
        impl Monoid for XorMonoid {
            fn identity() -> Self {
                Self(0)
            }
            fn combine(&self, other: &Self) -> Self {
                Self(self.0 ^ other.0)
            }
        }
        let items: Vec<XorMonoid> = (1..=11).map(XorMonoid).collect();
        let mut mt = MonoidSegmentTree::build(&items);
        mt.update(3, XorMonoid(99)).expect("update");
        let exp_xor = (2..8).fold(0u64, |acc, i| {
            acc ^ if i == 3 { 99 } else { (i + 1) as u64 }
        });
        assert_eq!(mt.query(2, 8).expect("q").0, exp_xor);

        // IntervalTree stabbing, overlap, and 1D point membership vs. linear oracle.
        let mut intervals = Vec::new();
        for i in 0..40 {
            let a = (rng.next_f64() * 20.0 - 10.0).round();
            let b = if i % 7 == 0 {
                a // degenerate point interval [a, a]
            } else {
                a + (rng.next_f64() * 6.0).round()
            };
            intervals.push([a, b]);
        }
        let pts_1d: Vec<f64> = (0..80).map(|_| rng.next_f64() * 24.0 - 12.0).collect();
        let itree = IntervalTree::build(&intervals, Some(&pts_1d)).expect("itree");

        // Test stabbing at endpoints, midpoints, and outside bounds.
        let mut probes = vec![-15.0, 15.0];
        for &[a, b] in &intervals {
            probes.push(a);
            probes.push(b);
            probes.push(0.5 * (a + b));
        }
        for &x in &probes {
            let got = itree.stab(x);
            let exp: Vec<u32> = intervals
                .iter()
                .enumerate()
                .filter(|&(_, &[a, b])| a <= x && x <= b)
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got, exp, "stab mismatch at x={x}");
        }

        // Test overlap and 1D point range membership.
        for _ in 0..50 {
            let u = rng.next_f64() * 22.0 - 11.0;
            let v = rng.next_f64() * 22.0 - 11.0;
            let (lo, hi) = (u.min(v), u.max(v));
            let got_ov = itree.query_overlap(lo, hi).expect("overlap");
            let exp_ov: Vec<u32> = intervals
                .iter()
                .enumerate()
                .filter(|&(_, &[a, b])| a <= hi && b >= lo)
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got_ov, exp_ov, "overlap mismatch on [{lo}, {hi}]");

            let got_pts = itree.query_points(lo, hi).expect("pts");
            let exp_pts: Vec<u32> = pts_1d
                .iter()
                .enumerate()
                .filter(|&(_, &x)| x >= lo && x <= hi)
                .map(|(i, _)| i as u32)
                .collect();
            assert_eq!(got_pts, exp_pts);
        }
    }

    #[test]
    fn btree_order_statistics_invariants_and_sfc_spatial_index() {
        let mut rng = Rng(0xCAFE_BABE_1234_5678u64);

        for &order in &[4usize, 8, 16] {
            let n = 150usize;
            let init: Vec<(OrderedF64, u32)> = (0..n)
                .map(|i| (OrderedF64((rng.next_f64() * 100.0).round() / 2.0), i as u32))
                .collect();
            let mut bt = BTree::bulk_load(&init, order).expect("bulk_load");
            bt.verify_invariants().expect("bulk_load invariants");
            let mut oracle = init.clone();
            oracle.sort();
            assert_eq!(bt.entries(), oracle);

            // Dynamic inserts + deletes with invariant verification after every mutation.
            for step in 0..80 {
                let k = OrderedF64((rng.next_f64() * 100.0).round() / 2.0);
                let v = (n + step) as u32;
                bt.insert(&[(k, v)]);
                oracle.push((k, v));
                oracle.sort();
                bt.verify_invariants().expect("invariants after insert");
            }
            for _ in 0..90 {
                let pick = (rng.next_u64() as usize) % oracle.len();
                let (k, v) = oracle.remove(pick);
                assert!(bt.remove(&[(k, Some(v))])[0]);
                bt.verify_invariants().expect("invariants after remove");
            }
            assert_eq!(bt.entries(), oracle);

            // Verify rank, select, predecessor, successor, and range_scan against oracle.
            for (i, &(k, v)) in oracle.iter().enumerate() {
                assert_eq!(bt.select(i).expect("select"), (k, v));
                let exp_rank = oracle.partition_point(|&(ok, _)| ok < k);
                assert_eq!(bt.rank(k), exp_rank);
                // When key is unique, select(rank(k)).0 == k.
                assert_eq!(bt.select(bt.rank(k)).expect("bijection").0, k);
            }
            for probe in [-5.0, 0.0, 12.25, 25.0, 50.0, 99.5, 120.0] {
                let kp = OrderedF64(probe);
                let exp_pred = oracle.iter().copied().rfind(|&(ok, _)| ok < kp);
                let exp_succ = oracle.iter().copied().find(|&(ok, _)| ok > kp);
                assert_eq!(bt.predecessor(kp), exp_pred);
                assert_eq!(bt.successor(kp), exp_succ);
            }
            let lo = OrderedF64(15.0);
            let hi = OrderedF64(65.0);
            let exp_range: Vec<_> = oracle
                .iter()
                .copied()
                .filter(|&(ok, _)| ok >= lo && ok <= hi)
                .collect();
            assert_eq!(bt.range_scan(lo, hi).expect("range"), exp_range);
        }

        // Morton 2D/3D and Hilbert 2D exact bijections.
        for &(x, y) in &[(0u32, 0u32), (1, 0), (0, 1), (13, 29), (65535, 12345)] {
            assert_eq!(morton_decode_2d(morton_encode_2d(x, y)), (x, y));
            let h = hilbert_encode_2d(x, y, 16).expect("hilbert");
            assert_eq!(hilbert_decode_2d(h, 16).expect("decode"), (x, y));
        }
        for &(x, y, z) in &[(0u32, 0u32, 0u32), (7, 19, 31), (1024, 2048, 4095)] {
            assert_eq!(morton_decode_3d(morton_encode_3d(x, y, z)), (x, y, z));
        }

        // Dynamic SpatialBTree streaming insert/remove/query_box vs. brute-force oracle.
        let mut pts: Vec<Option<[f64; 2]>> = (0..60)
            .map(|_| Some([rng.next_f64() * 20.0 - 10.0, rng.next_f64() * 20.0 - 10.0]))
            .collect();
        let init_pts: Vec<[f64; 2]> = pts.iter().flatten().copied().collect();
        let mut sbt = SpatialBTree::build(&init_pts, None, 8).expect("sbt");
        for _ in 0..20 {
            let p = [rng.next_f64() * 20.0 - 10.0, rng.next_f64() * 20.0 - 10.0];
            let id = sbt.insert(&[p]).expect("insert")[0];
            assert_eq!(id as usize, pts.len());
            pts.push(Some(p));
        }
        for rm in [0u32, 5, 17, 42, 65] {
            assert!(sbt.remove(&[rm])[0]);
            pts[rm as usize] = None;
        }
        for _ in 0..25 {
            let x0 = rng.next_f64() * 20.0 - 10.0;
            let x1 = rng.next_f64() * 20.0 - 10.0;
            let y0 = rng.next_f64() * 20.0 - 10.0;
            let y1 = rng.next_f64() * 20.0 - 10.0;
            let lo = [x0.min(x1), y0.min(y1)];
            let hi = [x0.max(x1), y0.max(y1)];
            let (_, got) = sbt.query_box(&[lo], &[hi]).expect("box");
            let exp: Vec<u32> = pts
                .iter()
                .enumerate()
                .filter_map(|(i, opt)| {
                    let [x, y] = (*opt)?;
                    (x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1]).then_some(i as u32)
                })
                .collect();
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn greedy_tree_permutation_proximity_and_veb_compaction_invariants() {
        let mut rng = Rng(0x3141_5926_5358_9793u64);
        let refs = rng.uniform_matrix(110, 3);
        let queries = rng.uniform_matrix(25, 3);

        // Naive O(n^2) Gonzalez greedy permutation oracle on Euclidean distance.
        let n = refs.nrows();
        let mut min_d = vec![f64::INFINITY; n];
        let mut chosen = vec![false; n];
        chosen[0] = true;
        for (i, slot) in min_d.iter_mut().enumerate().skip(1) {
            *slot = Euclidean.distance(row_slice(&refs, 0), row_slice(&refs, i));
        }
        let mut oracle_radii = vec![f64::INFINITY];
        for _ in 1..n {
            let mut best_i = 0usize;
            let mut best_d = -1.0_f64;
            for i in 0..n {
                if !chosen[i] && min_d[i] > best_d {
                    best_d = min_d[i];
                    best_i = i;
                }
            }
            chosen[best_i] = true;
            oracle_radii.push(best_d);
            for i in 0..n {
                if !chosen[i] {
                    let d = Euclidean.distance(row_slice(&refs, best_i), row_slice(&refs, i));
                    if d < min_d[i] {
                        min_d[i] = d;
                    }
                }
            }
        }

        let mut gt = GreedyTree::build(refs.view(), GreedyMetric::Euclidean, 0).expect("gt");
        gt.verify_invariants().expect("invariants");
        assert_eq!(gt.num_nodes(), 2 * n - 1);
        for (i, &exp_r) in oracle_radii.iter().enumerate().skip(1) {
            assert!(
                (gt.permutation().radii[i] - exp_r).abs() <= 1e-10,
                "greedy radius mismatch at {i}: {} vs {exp_r}",
                gt.permutation().radii[i]
            );
        }

        // Exact single-tree kNN, eps-approximate kNN, radius, and dual-tree EMST.
        let exp_knn = brute_knn(&refs, &queries, 6, &Euclidean);
        let exp_rad = brute_radius(&refs, &queries, 6.0, &Euclidean);
        let (_, kruskal_w) = brute_kruskal(&refs, &Euclidean, None);
        let oracle_emst: f64 = kruskal_w.iter().sum();

        for layout in [TreeLayout::Dfs, TreeLayout::Bfs, TreeLayout::Veb] {
            gt.compact(layout);
            gt.verify_invariants().expect("invariants after layout");
            let got_knn = gt.query_knn(queries.view(), 6, 0.0).expect("knn");
            assert_eq!(got_knn.indices, exp_knn.indices);
            for (g, e) in got_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-11);
            }
            let approx_knn = gt.query_knn(queries.view(), 6, 0.5).expect("approx knn");
            for (g, e) in approx_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!(*g <= e * 1.5 + 1e-10);
            }
            let got_rad = gt.query_radius(queries.view(), 6.0).expect("radius");
            assert_eq!(got_rad.indptr, exp_rad.indptr);
            assert_eq!(got_rad.indices, exp_rad.indices);

            let gt_emst = dual_tree_mst(&gt, TraversalConfig::default()).expect("gt emst");
            assert_eq!(gt_emst.edges.len(), n - 1);
            assert!((gt_emst.total_weight() - oracle_emst).abs() <= 1e-9);
        }

        // Verify r-net prefix packing & covering property.
        let net = gt.prefix_net(15);
        assert_eq!(net.len(), 15);
        let r_net = gt.permutation().radii[14];
        for a in 0..net.len() {
            for b in (a + 1)..net.len() {
                let d = Euclidean.distance(
                    row_slice(&refs, net[a] as usize),
                    row_slice(&refs, net[b] as usize),
                );
                assert!(d + 1e-10 >= r_net);
            }
        }

        // Verify KdTree vEB & BFS compaction produces identical results to DFS.
        let mut kd = KdTree::build(
            refs.view(),
            LpMetric::Euclidean,
            6,
            SplitRule::SlidingMidpoint,
        )
        .expect("kd");
        let kd_dfs_knn = kd.query_knn(queries.view(), 6).expect("dfs knn");
        let kd_dfs_emst = dual_tree_mst(&kd, TraversalConfig::default()).expect("dfs emst");
        for layout in [TreeLayout::Bfs, TreeLayout::Veb, TreeLayout::Dfs] {
            kd.compact(layout);
            let k_res = kd.query_knn(queries.view(), 6).expect("layout knn");
            assert_eq!(k_res.indices, kd_dfs_knn.indices);
            assert_eq!(k_res.distances, kd_dfs_knn.distances);
            let e_res = dual_tree_mst(&kd, TraversalConfig::default()).expect("layout emst");
            assert!((e_res.total_weight() - kd_dfs_emst.total_weight()).abs() <= 1e-11);
        }

        // Precomputed metric + duplicate points degeneracy on GreedyTree.
        let dup = Array2::from_elem((12, 2), 1.5);
        let dup_gt = GreedyTree::build(dup.view(), GreedyMetric::Euclidean, 0).expect("dup");
        dup_gt.verify_invariants().expect("dup invariants");
        assert_eq!(dup_gt.num_nodes(), 23);

        let n_pre = 30usize;
        let pts_pre = rng.uniform_matrix(n_pre, 3);
        let mut sq = vec![0.0_f64; n_pre * n_pre];
        for i in 0..n_pre {
            for j in 0..n_pre {
                sq[i * n_pre + j] =
                    Manhattan.distance(row_slice(&pts_pre, i), row_slice(&pts_pre, j));
            }
        }
        let pre = Precomputed::from_square(n_pre, &sq).expect("pre");
        let pre_gt = GreedyTree::from_precomputed(pre, 0).expect("pre gt");
        pre_gt.verify_invariants().expect("pre invariants");
        let pre_emst = dual_tree_mst(&pre_gt, TraversalConfig::default()).expect("pre emst");
        let (_, pre_kw) = brute_kruskal(&pts_pre, &Manhattan, None);
        assert!((pre_emst.total_weight() - pre_kw.iter().sum::<f64>()).abs() <= 1e-9);
    }

    #[test]
    fn non_lp_metrics_axioms_and_tree_exactness() {
        let mut rng = Rng(0x7007_CAFE_1337_ABCDu64);
        let n = 45usize;

        // Build domain-appropriate datasets for each non-Lp metric family.
        let discrete = {
            let data: Vec<f64> = (0..n * 6).map(|_| (rng.next_u64() % 4) as f64).collect();
            Array2::from_shape_vec((n, 6), data).expect("discrete")
        };
        let signed = rng.uniform_matrix(n, 4);
        let geo = {
            let mut data = Vec::with_capacity(n * 2);
            for _ in 0..n {
                data.push((rng.next_f64() - 0.5) * std::f64::consts::PI);
                data.push((rng.next_f64() - 0.5) * 2.0 * std::f64::consts::PI);
            }
            Array2::from_shape_vec((n, 2), data).expect("geo")
        };
        let nonneg = {
            let data: Vec<f64> = (0..n * 5)
                .map(|_| {
                    if rng.next_f64() < 0.25 {
                        0.0
                    } else {
                        rng.next_f64() * 5.0
                    }
                })
                .collect();
            Array2::from_shape_vec((n, 5), data).expect("nonneg")
        };

        let cases: Vec<(GeneralMetric, &Array2<f64>, f64)> = vec![
            (GeneralMetric::Hamming, &discrete, 0.55),
            (GeneralMetric::Canberra, &signed, 2.2),
            (GeneralMetric::Haversine, &geo, 0.8),
            (GeneralMetric::Jaccard, &nonneg, 0.65),
            (GeneralMetric::JensenShannon, &nonneg, 0.45),
            (GeneralMetric::Hellinger, &nonneg, 0.45),
        ];

        for (metric, pts, radius) in cases {
            // Verify metric axioms (non-negativity, identity, symmetry, triangle inequality).
            for i in 0..15 {
                let a = row_slice(pts, i);
                assert_eq!(metric.distance(a, a), 0.0);
                for j in 0..15 {
                    let b = row_slice(pts, j);
                    let dab = metric.distance(a, b);
                    assert!(dab >= 0.0);
                    assert!((dab - metric.distance(b, a)).abs() <= 1e-12);
                    for k in 0..10 {
                        let c = row_slice(pts, k);
                        let dac = metric.distance(a, c);
                        let dbc = metric.distance(b, c);
                        assert!(
                            dac <= dab + dbc + 1e-11,
                            "triangle inequality violated for {}: {dac} > {dab} + {dbc}",
                            metric.name()
                        );
                    }
                }
            }

            let queries = pts.slice(ndarray::s![0..12, ..]).to_owned();
            let exp_knn = brute_knn(pts, &queries, 5, &metric);
            let exp_rad = brute_radius(pts, &queries, radius, &metric);
            let (_, exp_mst_w) = brute_kruskal(pts, &metric, None);
            let exp_mst_total: f64 = exp_mst_w.iter().sum();

            // CoverTree exactness.
            let ct = CoverTree::build(pts.view(), metric.clone(), 1.3).expect("ct build");
            ct.verify_invariants().expect("ct invariants");
            let ct_knn = ct.query_knn(queries.view(), 5).expect("ct knn");
            for (g, e) in ct_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-10);
            }
            let ct_rad = ct.query_radius(queries.view(), radius).expect("ct rad");
            assert_eq!(ct_rad.indptr, exp_rad.indptr);
            let ct_emst = dual_tree_mst(&ct, TraversalConfig::default()).expect("ct emst");
            assert!((ct_emst.total_weight() - exp_mst_total).abs() <= 1e-9);

            // GreedyTree exactness.
            let gt = GreedyTree::build(pts.view(), metric.clone(), 0).expect("gt build");
            gt.verify_invariants().expect("gt invariants");
            let gt_knn = gt.query_knn(queries.view(), 5, 0.0).expect("gt knn");
            for (g, e) in gt_knn.distances.iter().zip(exp_knn.distances.iter()) {
                assert!((g - e).abs() <= 1e-10);
            }
            let gt_rad = gt.query_radius(queries.view(), radius).expect("gt rad");
            assert_eq!(gt_rad.indptr, exp_rad.indptr);
            let gt_emst = dual_tree_mst(&gt, TraversalConfig::default()).expect("gt emst");
            assert!((gt_emst.total_weight() - exp_mst_total).abs() <= 1e-9);

            // Prim reference EMST exactness.
            let prim = prim_mst_coords(pts.view(), &metric).expect("prim emst");
            assert!((prim.total_weight() - exp_mst_total).abs() <= 1e-9);
        }

        // Verify zero-vector edge cases & domain validation errors.
        assert_eq!(Hamming.distance(&[], &[]), 0.0);
        assert_eq!(Jaccard.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert_eq!(JensenShannon.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert!(
            (JensenShannon.distance(&[0.0, 0.0], &[1.0, 2.0]) - std::f64::consts::LN_2.sqrt())
                .abs()
                <= 1e-12
        );
        assert_eq!(Hellinger.distance(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert_eq!(Hellinger.distance(&[0.0, 0.0], &[1.0, 2.0]), 1.0);
        assert!(CoverTree::build(signed.view(), GeneralMetric::Haversine, 1.3).is_err());
        assert!(CoverTree::build(signed.view(), GeneralMetric::Jaccard, 1.3).is_err());
        assert!(GreedyTree::build(signed.view(), GeneralMetric::JensenShannon, 0).is_err());
        assert!(GreedyTree::build(signed.view(), GeneralMetric::Hellinger, 0).is_err());
    }

    #[test]
    fn split_tree_fair_splits_adversarial_and_queries() {
        let mut rng = Rng(0x3141_5926_5358_9793u64);
        for &dim in &[1usize, 2, 3, 5] {
            let refs = rng.uniform_matrix(110, dim);
            let queries = rng.uniform_matrix(25, dim);
            for metric in [
                LpMetric::Euclidean,
                LpMetric::Manhattan,
                LpMetric::Chebyshev,
            ] {
                let mut st = SplitTree::build(refs.view(), metric).expect("split build");
                st.verify_invariants().expect("invariants");
                assert!(st.root_radius() > 0.0);

                let exp_knn = brute_knn(&refs, &queries, 6, &metric);
                let got_knn = st.query_knn(queries.view(), 6).expect("knn");
                assert_eq!(got_knn.indices, exp_knn.indices);
                for (g, e) in got_knn.distances.iter().zip(exp_knn.distances.iter()) {
                    assert!((g - e).abs() <= 1e-11);
                }

                let radius = if dim == 1 { 3.0 } else { 7.5 };
                let exp_rad = brute_radius(&refs, &queries, radius, &metric);
                let got_rad = st.query_radius(queries.view(), radius).expect("radius");
                assert_eq!(got_rad.indptr, exp_rad.indptr);
                assert_eq!(got_rad.indices, exp_rad.indices);

                let counts = st.count_radius(queries.view(), radius).expect("count");
                for qi in 0..queries.nrows() {
                    assert_eq!(counts[qi], exp_rad.indptr[qi + 1] - exp_rad.indptr[qi]);
                }

                // Dual-tree EMST matches Prim oracle, and vEB compaction preserves queries.
                let dt_emst = dual_tree_mst(&st, TraversalConfig::default()).expect("emst");
                let prim = prim_mst_coords(refs.view(), &metric).expect("prim");
                assert!((dt_emst.total_weight() - prim.total_weight()).abs() <= 1e-10);

                st.compact(TreeLayout::Veb);
                st.verify_invariants().expect("veb invariants");
                let veb_knn = st.query_knn(queries.view(), 6).expect("veb knn");
                assert_eq!(veb_knn.indices, exp_knn.indices);
            }
        }

        // Adversarial exponentially decaying sequence x_i = 2^{-i} (depth O(n) worst-case).
        let n_adv = 400usize;
        let mut adv_data = Vec::with_capacity(n_adv * 2);
        for i in 0..n_adv {
            let v = 0.5_f64.powi(i as i32);
            adv_data.push(v);
            adv_data.push(0.0);
        }
        let adv = Array2::from_shape_vec((n_adv, 2), adv_data).expect("adv");
        let adv_tree = SplitTree::build(adv.view(), LpMetric::Euclidean).expect("adv build");
        adv_tree.verify_invariants().expect("adv invariants");

        // Degenerates: empty, singleton, and all-identical duplicates.
        let empty = Array2::<f64>::zeros((0, 2));
        let et = SplitTree::build(empty.view(), LpMetric::Euclidean).expect("empty");
        assert_eq!(et.root(), NULL_NODE);
        assert_eq!(et.root_radius(), 0.0);

        let dup = Array2::from_elem((16, 3), 2.5);
        let dt = SplitTree::build(dup.view(), LpMetric::Euclidean).expect("dup");
        assert_eq!(dt.num_nodes(), 1);
        assert_eq!(dt.root_radius(), 0.0);
        dt.verify_invariants().expect("dup invariants");
    }

    #[test]
    fn wspd_invariants_and_geometric_algorithms_across_trees() {
        let mut rng = Rng(0x2718_2818_2845_9045u64);
        let pts = rng.uniform_matrix(75, 2);
        let n = pts.nrows();

        // Precompute exact pairwise Euclidean distances for oracle verification.
        let mut all_pairs: Vec<(f64, PointId, PointId)> = Vec::with_capacity(n * (n - 1) / 2);
        let mut exact_nn_dist = vec![f64::INFINITY; n];
        let mut exact_nn_id = vec![PointId::MAX; n];
        let mut true_diam = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let d = Euclidean.distance(row_slice(&pts, i), row_slice(&pts, j));
                all_pairs.push((d, i as PointId, j as PointId));
                if d > true_diam {
                    true_diam = d;
                }
                if d < exact_nn_dist[i] {
                    exact_nn_dist[i] = d;
                    exact_nn_id[i] = j as PointId;
                }
                if d < exact_nn_dist[j] {
                    exact_nn_dist[j] = d;
                    exact_nn_id[j] = i as PointId;
                }
            }
        }
        all_pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let true_mst = prim_mst_coords(pts.view(), &Euclidean)
            .expect("prim")
            .total_weight();

        let st = SplitTree::build(pts.view(), LpMetric::Euclidean).expect("split build");
        let w = Wspd::build(&st, 2.5).expect("wspd");
        w.verify_invariants(&st).expect("wspd invariants");

        // 1. Exact closest pair & k-closest pairs.
        let (cp, cp_d) = w.closest_pair(&st).expect("cp").expect("some");
        assert_eq!(cp, [all_pairs[0].1, all_pairs[0].2]);
        assert!((cp_d - all_pairs[0].0).abs() <= 1e-12);

        for &k in &[1usize, 5, 25, 100] {
            let kcp = w.k_closest_pairs(&st, k);
            assert_eq!(kcp.len(), k);
            for idx in 0..k {
                assert_eq!(kcp[idx].0, [all_pairs[idx].1, all_pairs[idx].2]);
                assert!((kcp[idx].1 - all_pairs[idx].0).abs() <= 1e-12);
            }
        }

        // 2. All-nearest neighbors (exact and (1 + 2/s)-approx).
        let exact_ann = w.all_nearest_neighbors(&st, false).expect("exact ann");
        let approx_ann = w.all_nearest_neighbors(&st, true).expect("approx ann");
        for i in 0..n {
            assert_eq!(exact_ann.indices[i], exact_nn_id[i]);
            assert!((exact_ann.distances[i] - exact_nn_dist[i]).abs() <= 1e-11);
            assert!(approx_ann.distances[i] <= (1.0 + 2.0 / 2.5) * exact_nn_dist[i] + 1e-11);
        }

        // 3. t-Spanner verified via all-pairs shortest paths (Dijkstra) across all 3 methods,
        // plus exact equivalence of WSPD-backed greedy spanner against brute-force greedy oracle.
        let target_t = 2.0_f64;
        let s_span = Wspd::required_spanner_separation(&st, target_t);
        let w_span = Wspd::build(&st, s_span).expect("span wspd");
        w_span.verify_invariants(&st).expect("span invariants");
        let sp_wspd = w_span.spanner(&st);
        assert!((sp_wspd.stretch - target_t).abs() <= 1e-12);
        let sp_pruned = Wspd::build_spanner(&st, target_t, SpannerMethod::Pruned).expect("pruned");
        let sp_greedy = Wspd::build_spanner(&st, target_t, SpannerMethod::Greedy).expect("greedy");
        assert!(sp_greedy.edges.len() * 5 < sp_wspd.edges.len());
        assert!(sp_pruned.edges.len() * 5 < sp_wspd.edges.len());

        // Exact O(n^2) greedy spanner oracle over `all_pairs`.
        let mut oracle_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut oracle_edges: Vec<[PointId; 2]> = Vec::new();
        for &(w_e, u, v) in &all_pairs {
            let mut dist = vec![f64::INFINITY; n];
            let mut used = vec![false; n];
            dist[u as usize] = 0.0;
            for _ in 0..n {
                let mut cur = usize::MAX;
                let mut best = f64::INFINITY;
                for i in 0..n {
                    if !used[i] && dist[i] < best {
                        best = dist[i];
                        cur = i;
                    }
                }
                if cur == usize::MAX || best > target_t * w_e {
                    break;
                }
                if cur == v as usize {
                    break;
                }
                used[cur] = true;
                for &(nb, ew) in &oracle_adj[cur] {
                    if dist[cur] + ew < dist[nb] {
                        dist[nb] = dist[cur] + ew;
                    }
                }
            }
            if dist[v as usize] > target_t * w_e {
                oracle_adj[u as usize].push((v as usize, w_e));
                oracle_adj[v as usize].push((u as usize, w_e));
                oracle_edges.push([u, v]);
            }
        }
        assert_eq!(
            sp_greedy.edges, oracle_edges,
            "WSPD-backed greedy spanner must match exact O(n^2) greedy spanner identically"
        );

        for sp in [&sp_wspd, &sp_pruned, &sp_greedy] {
            let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for (&[u, v], &wt) in sp.edges.iter().zip(sp.weights.iter()) {
                adj[u as usize].push((v as usize, wt));
                adj[v as usize].push((u as usize, wt));
            }
            // Check shortest-path stretch from first 15 sources to all targets.
            for src in 0..15 {
                let mut dist = vec![f64::INFINITY; n];
                let mut used = vec![false; n];
                dist[src] = 0.0;
                for _ in 0..n {
                    let mut u = usize::MAX;
                    let mut best = f64::INFINITY;
                    for i in 0..n {
                        if !used[i] && dist[i] < best {
                            best = dist[i];
                            u = i;
                        }
                    }
                    if u == usize::MAX {
                        break;
                    }
                    used[u] = true;
                    for &(v, wt) in &adj[u] {
                        if dist[u] + wt < dist[v] {
                            dist[v] = dist[u] + wt;
                        }
                    }
                }
                for (dst, &g_d) in dist.iter().enumerate() {
                    if dst != src {
                        let eu = Euclidean.distance(row_slice(&pts, src), row_slice(&pts, dst));
                        assert!(
                            g_d <= target_t * eu + 1e-10,
                            "stretch exceeded: {g_d} > {target_t} * {eu}"
                        );
                    }
                }
            }
        }

        // 4. (1 - eps)-approximate diameter.
        let eps_d = 0.1_f64;
        let w_diam = Wspd::build(&st, 4.0 / eps_d).expect("diam wspd");
        let diam = w_diam.diameter(&st);
        assert!(diam.distance >= (1.0 - eps_d) * true_diam - 1e-11);
        assert!(diam.distance <= true_diam + 1e-11);
        assert!(diam.upper_bound >= true_diam - 1e-11);

        // 5. (1 + eps)-approximate EMST and exact BCP EMST.
        let approx_mst = w.mst(&st, MstMethod::Approx).expect("approx mst");
        assert_eq!(approx_mst.edges.len(), n - 1);
        assert!(approx_mst.total_weight() >= true_mst - 1e-10);
        assert!(approx_mst.total_weight() <= (1.0 + 4.0 / 2.5) * true_mst + 1e-10);

        let exact_mst = w.mst(&st, MstMethod::Bcp).expect("bcp mst");
        assert_eq!(exact_mst.edges.len(), n - 1);
        assert!((exact_mst.total_weight() - true_mst).abs() <= 1e-10);

        // 6. Metric WSPD on GreedyTree and CoverTree (Haversine on S^2).
        let mut geo_data = Vec::with_capacity(50 * 2);
        for _ in 0..50 {
            geo_data.push((rng.next_f64() - 0.5) * 2.5);
            geo_data.push((rng.next_f64() - 0.5) * 5.0);
        }
        let geo = Array2::from_shape_vec((50, 2), geo_data).expect("geo");
        let gt = GreedyTree::build(geo.view(), GeneralMetric::Haversine, 0).expect("gt");
        let w_gt = Wspd::build(&gt, 2.5).expect("gt wspd");
        w_gt.verify_invariants(&gt).expect("gt wspd invariants");
        let gt_mst = w_gt.mst(&gt, MstMethod::Bcp).expect("gt bcp mst");
        let geo_prim = prim_mst_coords(geo.view(), &GeneralMetric::Haversine).expect("geo prim");
        assert!((gt_mst.total_weight() - geo_prim.total_weight()).abs() <= 1e-9);

        let ct = CoverTree::build(geo.view(), GeneralMetric::Haversine, 1.5).expect("ct");
        let w_ct = Wspd::build(&ct, 2.5).expect("ct wspd");
        w_ct.verify_invariants(&ct).expect("ct wspd invariants");
        let ct_mst = w_ct.mst(&ct, MstMethod::Bcp).expect("ct bcp mst");
        assert!((ct_mst.total_weight() - geo_prim.total_weight()).abs() <= 1e-9);
    }

    #[test]
    fn segment_tree_elementary_intervals_tree_descent_and_klee_2d() {
        // 1. Lee's 2m - 1 topological boundary semantics (closed vs open vs point intervals).
        let ivs = [[1.0, 3.0], [3.0, 5.0], [3.0, 3.0]];
        let mut st =
            SegmentTree::from_intervals(&ivs, IntervalBoundary::Closed, None, SegmentOp::Sum)
                .expect("from_intervals");
        assert_eq!(st.endpoints(), &[1.0, 3.0, 5.0]);
        assert_eq!(st.len(), 5);
        assert_eq!(st.num_intervals(), 3);
        assert_eq!(st.stab(1.0).unwrap(), vec![0]);
        assert_eq!(st.stab(2.0).unwrap(), vec![0]);
        assert_eq!(st.stab(3.0).unwrap(), vec![0, 1, 2]);
        assert_eq!(st.stab(5.0).unwrap(), vec![1]);
        assert!(st.stab(0.5).unwrap().is_empty());
        assert!(st.stab(5.5).unwrap().is_empty());
        assert!((st.stab_count(3.0).unwrap() - 3.0).abs() <= 1e-12);
        assert!((st.measure(None).unwrap() - 4.0).abs() <= 1e-12);
        assert!((st.measure(Some((1.5, 4.25))).unwrap() - 2.75).abs() <= 1e-12);
        assert_eq!(st.n_components(), 1);
        let (max_d, coord) = st.max_depth(None).unwrap();
        assert!((max_d - 3.0).abs() <= 1e-12);
        assert!((coord.unwrap() - 3.0).abs() <= 1e-12);

        // Semi-dynamic delete of [3, 3] and [1, 3]
        assert!(st.delete_interval(2).unwrap());
        assert!(!st.delete_interval(2).unwrap());
        assert_eq!(st.stab(3.0).unwrap(), vec![0, 1]);
        assert_eq!(st.n_components(), 1);
        assert!(st.delete_interval(0).unwrap());
        assert!((st.measure(None).unwrap() - 2.0).abs() <= 1e-12);
        assert_eq!(st.stab(2.0).unwrap(), Vec::<u32>::new());
        assert_eq!(st.stab(3.0).unwrap(), vec![1]);

        // Open intervals (1, 3) and (3, 5) leave pinhole at x=3 -> 2 components, measure=4.
        let mut st_open = SegmentTree::from_intervals(
            &[[1.0, 3.0], [3.0, 5.0]],
            IntervalBoundary::Open,
            None,
            SegmentOp::Sum,
        )
        .expect("open intervals");
        assert!(st_open.stab(3.0).unwrap().is_empty());
        assert_eq!(st_open.n_components(), 2);
        assert!((st_open.measure(None).unwrap() - 4.0).abs() <= 1e-12);
        assert!(
            (st_open
                .query_coord(1.5, 4.5, IntervalBoundary::Closed)
                .unwrap()
                .value
                - 3.0)
                .abs()
                <= 1e-12
        );

        // 2. Tree-descent O(log n) search: find_first_ge & prefix_lower_bound.
        let vals = [1.0, 3.0, 2.0, 7.0, 4.0, 9.0, 0.0, 5.0];
        let mut arr = SegmentTree::build(&vals, SegmentOp::Sum).expect("build");
        arr.range_add(1, 5, 2.0).unwrap(); // [1, 5, 4, 9, 6, 9, 0, 5]
        let mat = arr.to_vec();
        for l in 0..mat.len() {
            for r in l..=mat.len() {
                for &thr in &[0.0, 4.5, 6.0, 9.0, 10.0] {
                    let expected = (l..r).find(|&i| mat[i] >= thr);
                    assert_eq!(arr.find_first_ge(l, r, thr).unwrap(), expected);
                }
            }
        }
        for target in [0.0, 0.5, 1.0, 6.0, 10.0, 19.0, 39.0, 40.0] {
            let mut acc = 0.0;
            let expected = (0..mat.len()).find(|&i| {
                acc += mat[i];
                acc >= target
            });
            assert_eq!(arr.prefix_lower_bound(target).unwrap(), expected);
        }

        // 3. Klee 2D union area & perimeter vs exact coordinate-grid oracle.
        let rects = [
            [0.0, 0.0, 2.0, 2.0],
            [1.0, 1.0, 3.0, 3.0],
            [3.0, 1.0, 4.0, 3.0], // touches vertically at x=3
            [0.0, 2.0, 2.0, 3.0], // touches horizontally at y=2
            [5.0, 0.0, 6.0, 1.0], // disjoint
            [6.0, 1.0, 7.0, 2.0], // corner-touching at (6, 1)
        ];
        // Grid oracle over unit integer grid [0..7] x [0..3].
        let mut grid = [[false; 3]; 7];
        for &[x0, y0, x1, y1] in &rects {
            for col in &mut grid[(x0 as usize)..(x1 as usize)] {
                for cell in &mut col[(y0 as usize)..(y1 as usize)] {
                    *cell = true;
                }
            }
        }
        let mut oracle_area = 0.0;
        let mut oracle_perim = 0.0;
        for x in 0..7 {
            for y in 0..3 {
                if !grid[x][y] {
                    continue;
                }
                oracle_area += 1.0;
                if x == 0 || !grid[x - 1][y] {
                    oracle_perim += 1.0;
                }
                if x == 6 || !grid[x + 1][y] {
                    oracle_perim += 1.0;
                }
                if y == 0 || !grid[x][y - 1] {
                    oracle_perim += 1.0;
                }
                if y == 2 || !grid[x][y + 1] {
                    oracle_perim += 1.0;
                }
            }
        }
        assert!((union_area_2d(&rects).unwrap() - oracle_area).abs() <= 1e-12);
        assert!((union_perimeter_2d(&rects).unwrap() - oracle_perim).abs() <= 1e-12);
    }

    #[test]
    fn parallel_batch_queries_and_barnes_hut_match_oracles() {
        // Use m = 320 >= PAR_THRESHOLD (256) to exercise Rayon parallel paths under `--features parallel`.
        let mut rng = Rng(0xFACE_0123);
        let refs = rng.uniform_matrix(180, 2);
        let queries = rng.uniform_matrix(320, 2);

        let kd = KdTree::build(
            refs.view(),
            LpMetric::Euclidean,
            8,
            SplitRule::SlidingMidpoint,
        )
        .expect("kd");
        let ct = CoverTree::build(refs.view(), CoverMetric::Euclidean, 1.4).expect("ct");
        let gt = GreedyTree::build(refs.view(), GreedyMetric::Euclidean, 0).expect("gt");
        let st = SplitTree::build(refs.view(), LpMetric::Euclidean).expect("st");
        let qt = QuadTree::build(refs.view(), None, 8, 24).expect("qt");

        let kd_knn = kd.query_knn(queries.view(), 5).expect("kd knn");
        let ct_knn = ct.query_knn(queries.view(), 5).expect("ct knn");
        let gt_knn = gt.query_knn(queries.view(), 5, 0.0).expect("gt knn");
        let st_knn = st.query_knn(queries.view(), 5).expect("st knn");
        let qt_knn = qt.query_knn(queries.view(), 5).expect("qt knn");
        for other in [&ct_knn, &gt_knn, &st_knn, &qt_knn] {
            assert_eq!(kd_knn.indices, other.indices);
            for (a, b) in kd_knn.distances.iter().zip(other.distances.iter()) {
                assert!((a - b).abs() <= 1e-11);
            }
        }

        let r = 0.65;
        let kd_rad = kd.query_radius(queries.view(), r).expect("kd rad");
        let ct_rad = ct.query_radius(queries.view(), r).expect("ct rad");
        let gt_rad = gt.query_radius(queries.view(), r).expect("gt rad");
        let st_rad = st.query_radius(queries.view(), r).expect("st rad");
        let qt_rad = qt.query_radius(queries.view(), r).expect("qt rad");
        for other in [&ct_rad, &gt_rad, &st_rad, &qt_rad] {
            assert_eq!(kd_rad.indptr, other.indptr);
            assert_eq!(kd_rad.indices, other.indices);
        }

        let kd_cnt = kd.count_radius(queries.view(), r).expect("kd cnt");
        assert_eq!(kd_cnt, ct.count_radius(queries.view(), r).expect("ct cnt"));
        assert_eq!(kd_cnt, gt.count_radius(queries.view(), r).expect("gt cnt"));
        assert_eq!(kd_cnt, st.count_radius(queries.view(), r).expect("st cnt"));
        assert_eq!(kd_cnt, qt.count_radius(queries.view(), r).expect("qt cnt"));

        let weights = vec![1.0_f64; refs.nrows()];
        let targets: Vec<[f64; 2]> = queries
            .rows()
            .into_iter()
            .map(|row| [row[0], row[1]])
            .collect();
        let kernel = GaussianKernel::new(0.8);
        let (bh_out, bh_stats) =
            evaluate_barnes_hut::<CentroidSummary, _>(&qt, &weights, &targets, &kernel, 0.0, None)
                .expect("bh");
        let direct = evaluate_direct::<CentroidSummary, _>(&qt, &weights, &targets, &kernel, None)
            .expect("direct");
        assert_eq!(bh_stats.direct_evals, (refs.nrows() * targets.len()) as u64);
        for (a, b) in bh_out.iter().zip(direct.iter()) {
            assert!((a - b).abs() <= 1e-12);
        }
    }

    #[test]
    fn nn_descent_recall_beam_search_and_degeneracies() {
        let mut rng = Rng(0x55AA_1234);
        let pts = rng.uniform_matrix(240, 12);
        let queries = rng.uniform_matrix(280, 12);

        let cfg = NNDescentConfig {
            n_neighbors: 12,
            seed: 7,
            ..NNDescentConfig::default()
        };
        let index = NNDescent::build(pts.view(), GeneralMetric::Euclidean, cfg).expect("build");
        let graph = index.neighbor_graph();
        assert_eq!(graph.num_queries, 240);
        assert_eq!(graph.k, 12);

        // Compare neighbor graph recall against brute-force non-self exact 12-NN.
        let exact_all = brute_knn(&pts, &pts, 13, &Euclidean);
        let mut hits = 0usize;
        let total = 240 * 12;
        for i in 0..240 {
            let exact_row = &exact_all.indices[i * 13 + 1..(i + 1) * 13];
            let got_row = &graph.indices[i * 12..(i + 1) * 12];
            for &g in got_row {
                assert_ne!(g, i as PointId, "self-loop in neighbor_graph");
                if exact_row.contains(&g) {
                    hits += 1;
                }
            }
        }
        let recall = hits as f64 / total as f64;
        assert!(recall >= 0.96, "graph recall too low: {recall:.4}");

        // Out-of-sample beam search recall (m = 280 >= PAR_THRESHOLD exercises Rayon path).
        let exact_q = brute_knn(&pts, &queries, 10, &Euclidean);
        let approx_q = index.query_knn(queries.view(), 10, 0.25).expect("query");
        let mut q_hits = 0usize;
        for qi in 0..280 {
            let er = &exact_q.indices[qi * 10..(qi + 1) * 10];
            let gr = &approx_q.indices[qi * 10..(qi + 1) * 10];
            for &g in gr {
                if er.contains(&g) {
                    q_hits += 1;
                }
            }
        }
        let q_recall = q_hits as f64 / (280.0 * 10.0);
        assert!(q_recall >= 0.95, "query recall too low: {q_recall:.4}");

        // Precomputed metric space recall.
        let n_pre = 80;
        let p_pre = rng.uniform_matrix(n_pre, 4);
        let mut sq = vec![0.0_f64; n_pre * n_pre];
        for i in 0..n_pre {
            for j in (i + 1)..n_pre {
                let d = Manhattan.distance(row_slice(&p_pre, i), row_slice(&p_pre, j));
                sq[i * n_pre + j] = d;
                sq[j * n_pre + i] = d;
            }
        }
        let pre = Precomputed::from_square(n_pre, &sq).expect("pre");
        let pre_idx = NNDescent::from_precomputed(
            pre,
            NNDescentConfig {
                n_neighbors: 8,
                seed: 11,
                ..NNDescentConfig::default()
            },
        )
        .expect("pre build");
        assert_eq!(pre_idx.neighbor_graph().k, 8);
        assert!(pre_idx.query_knn(p_pre.view(), 4, 0.1).is_err());

        // Degenerates: empty and singleton.
        let empty = Array2::<f64>::zeros((0, 3));
        let e_idx = NNDescent::build(empty.view(), GeneralMetric::Euclidean, cfg).expect("empty");
        assert_eq!(e_idx.neighbor_graph().k, 0);
        assert_eq!(e_idx.query_knn(empty.view(), 5, 0.1).unwrap().k, 0);

        let one = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).unwrap();
        let o_idx = NNDescent::build(one.view(), GeneralMetric::Euclidean, cfg).expect("one");
        assert_eq!(o_idx.neighbor_graph().k, 0);
        let oq = o_idx.query_knn(one.view(), 3, 0.1).unwrap();
        assert_eq!(oq.k, 1);
        assert_eq!(oq.indices, vec![0]);
    }

    #[test]
    fn evaluate_direct_and_barnes_hut_cancelling_signed_weights() {
        // Adjacent pairs with exact +1 / -1 cancelling weights inside shared cells.
        let coords = vec![
            0.0, 0.0, 0.1, 0.05, 0.2, 0.1, 0.25, 0.15, 5.0, 5.0, 5.1, 5.05, 5.2, 5.1, 5.25, 5.15,
            -4.0, 3.0, -3.9, 3.1, -3.8, 3.05, -3.7, 3.15,
        ];
        let n = coords.len() / 2;
        let pts = Array2::from_shape_vec((n, 2), coords).expect("shape");
        let weights: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let qt = QuadTree::build(pts.view(), Some(&weights), 4, 16).expect("qt");
        let targets: Vec<[f64; 2]> = pts.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let self_ids: Vec<PointId> = (0..n as PointId).collect();
        let ker = InverseDistanceKernel::new(0.2);

        let mut oracle = vec![[0.0_f64; 2]; n];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let rx = targets[i][0] - targets[j][0];
                let ry = targets[i][1] - targets[j][1];
                let coeff = weights[j] / (rx * rx + ry * ry + 0.04);
                oracle[i][0] += rx * coeff;
                oracle[i][1] += ry * coeff;
            }
        }

        let direct =
            evaluate_direct::<CentroidSummary, _>(&qt, &weights, &targets, &ker, Some(&self_ids))
                .expect("direct");
        let (bh_zero, bh_stats) = evaluate_barnes_hut::<CentroidSummary, _>(
            &qt,
            &weights,
            &targets,
            &ker,
            0.0,
            Some(&self_ids),
        )
        .expect("bh");
        assert_eq!(bh_stats.far_field_evals, 0);
        assert_eq!(bh_stats.direct_evals, (n * (n - 1)) as u64);
        for i in 0..n {
            assert!((direct[i][0] - oracle[i][0]).abs() <= 1e-13);
            assert!((direct[i][1] - oracle[i][1]).abs() <= 1e-13);
            assert!((bh_zero[i][0] - oracle[i][0]).abs() <= 1e-13);
            assert!((bh_zero[i][1] - oracle[i][1]).abs() <= 1e-13);
        }
    }

    #[test]
    fn dual_tree_fmm_derivatives_l2l_and_convergence() {
        // 1. Central finite-difference verification of M2L gradients and Jacobians.
        let s = CentroidSummary {
            weight: 2.3,
            centroid: [-1.4, 0.7],
        };
        let t = [2.1, -1.9];
        let h = 1e-6;

        let check_scalar =
            |k: &dyn DualKernelSum<CentroidSummary, LinearScalarModel, Output = f64>| {
                let m = k.cell_to_cell(t, &s);
                let f0 = k.far_field(t, &s);
                assert!((m.val - f0).abs() <= 1e-13);
                let gx = (k.far_field([t[0] + h, t[1]], &s) - k.far_field([t[0] - h, t[1]], &s))
                    / (2.0 * h);
                let gy = (k.far_field([t[0], t[1] + h], &s) - k.far_field([t[0], t[1] - h], &s))
                    / (2.0 * h);
                assert!((m.grad[0] - gx).abs() <= 1e-8);
                assert!((m.grad[1] - gy).abs() <= 1e-8);
            };
        check_scalar(&GaussianKernel::new(2.2));
        check_scalar(&LogarithmicKernel::new(0.3));
        check_scalar(&LaplaceKernel::new(2.2));
        check_scalar(&ScalarCauchyKernel::new(2.2));
        check_scalar(&Matern32Kernel::new(2.2));

        let check_vec =
            |k: &dyn DualKernelSum<CentroidSummary, LinearVectorModel, Output = [f64; 2]>| {
                let m = k.cell_to_cell(t, &s);
                let f0 = k.far_field(t, &s);
                assert!((m.val[0] - f0[0]).abs() <= 1e-13);
                assert!((m.val[1] - f0[1]).abs() <= 1e-13);
                let px = k.far_field([t[0] + h, t[1]], &s);
                let mx = k.far_field([t[0] - h, t[1]], &s);
                let py = k.far_field([t[0], t[1] + h], &s);
                let my = k.far_field([t[0], t[1] - h], &s);
                for row in 0..2 {
                    let dfdx = (px[row] - mx[row]) / (2.0 * h);
                    let dfdy = (py[row] - my[row]) / (2.0 * h);
                    assert!((m.jac[row][0] - dfdx).abs() <= 1e-8);
                    assert!((m.jac[row][1] - dfdy).abs() <= 1e-8);
                }
            };
        check_vec(&InverseSquareKernel::new(0.3));
        check_vec(&InverseDistanceKernel::new(0.3));
        check_vec(&CauchyKernel::new(2.2));

        // 2. L2L shift associativity.
        let d1 = [0.4, -0.7];
        let d2 = [-0.25, 0.9];
        let sm = LinearScalarModel {
            val: 1.5,
            grad: [-0.8, 1.2],
        };
        let sm_a = sm.shift(d1).shift(d2);
        let sm_b = sm.shift([d1[0] + d2[0], d1[1] + d2[1]]);
        assert!((sm_a.val - sm_b.val).abs() <= 1e-14);
        assert!((sm_a.grad[0] - sm_b.grad[0]).abs() <= 1e-14);
        assert!((sm_a.grad[1] - sm_b.grad[1]).abs() <= 1e-14);

        let vm = LinearVectorModel {
            val: [0.6, -1.1],
            jac: [[0.3, -0.2], [-0.2, 0.7]],
        };
        let vm_a = vm.shift(d1).shift(d2);
        let vm_b = vm.shift([d1[0] + d2[0], d1[1] + d2[1]]);
        for i in 0..2 {
            assert!((vm_a.val[i] - vm_b.val[i]).abs() <= 1e-14);
        }

        // 3. Monochromatic & bichromatic parity, pure-M2L order-1 accuracy, and degeneracies.
        let mut rng = Rng(0xF00D_CAFE);
        let pts = rng.uniform_matrix(150, 2);
        let q_pts = rng.uniform_matrix(80, 2);
        let weights: Vec<f64> = (0..150).map(|_| 0.5 + rng.next_f64() * 1.5).collect();
        let qt = QuadTree::build(pts.view(), Some(&weights), 6, 24).expect("qt");
        let q_tree = QuadTree::build(q_pts.view(), None, 6, 24).expect("q_tree");
        let targets: Vec<[f64; 2]> = pts.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let self_ids: Vec<PointId> = (0..150 as PointId).collect();

        let ker = InverseDistanceKernel::new(0.25);
        let exact =
            evaluate_direct::<CentroidSummary, _>(&qt, &weights, &targets, &ker, Some(&self_ids))
                .expect("direct");

        for order in [
            TraversalOrder::DepthFirst,
            TraversalOrder::BestFirst,
            TraversalOrder::BreadthFirst,
        ] {
            let cfg = DualKernelConfig {
                theta: 0.6,
                order,
                pruning: false,
                exclude_self: true,
                m2p_threshold: 0,
            };
            let (out, stats) = evaluate_dual_kernel_sum::<CentroidSummary, LinearVectorModel, _>(
                &qt, &qt, &weights, &ker, cfg,
            )
            .expect("fmm no-prune");
            assert_eq!(stats.m2l_evals, 0);
            assert_eq!(stats.m2p_evals, 0);
            assert_eq!(stats.p2p_evals, 150 * 149);
            for i in 0..150 {
                assert!((out[i][0] - exact[i][0]).abs() <= 1e-11);
                assert!((out[i][1] - exact[i][1]).abs() <= 1e-11);
            }
        }

        let cfg_m2l = DualKernelConfig {
            theta: 0.5,
            order: TraversalOrder::DepthFirst,
            pruning: true,
            exclude_self: true,
            m2p_threshold: 0,
        };
        let (out0, st0) = evaluate_dual_kernel_sum::<CentroidSummary, ConstantVectorModel, _>(
            &qt, &qt, &weights, &ker, cfg_m2l,
        )
        .expect("fmm0");
        let (out1, st1) = evaluate_dual_kernel_sum::<CentroidSummary, LinearVectorModel, _>(
            &qt, &qt, &weights, &ker, cfg_m2l,
        )
        .expect("fmm1");
        assert!(st0.m2l_evals > 0 && st1.m2l_evals == st0.m2l_evals);
        let rel_err = |a: &[[f64; 2]]| -> f64 {
            let num: f64 = a
                .iter()
                .zip(exact.iter())
                .map(|(x, y)| (x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2))
                .sum::<f64>()
                .sqrt();
            let den: f64 = exact
                .iter()
                .map(|y| y[0] * y[0] + y[1] * y[1])
                .sum::<f64>()
                .sqrt();
            num / den
        };
        let e0 = rel_err(&out0);
        let e1 = rel_err(&out1);
        assert!(e1 < e0, "order=1 ({e1:.4e}) should beat order=0 ({e0:.4e})");
        assert!(e1 < 2e-2, "order=1 error too large: {e1:.4e}");

        let g_ker = GaussianKernel::new(3.0);
        let b_targets: Vec<[f64; 2]> = q_pts.rows().into_iter().map(|r| [r[0], r[1]]).collect();
        let b_exact =
            evaluate_direct::<CentroidSummary, _>(&qt, &weights, &b_targets, &g_ker, None)
                .expect("b_direct");
        let (b_fmm, b_st) = evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            &q_tree,
            &qt,
            &weights,
            &g_ker,
            DualKernelConfig {
                theta: 0.4,
                exclude_self: false,
                ..DualKernelConfig::default()
            },
        )
        .expect("b_fmm");
        assert!(b_st.m2l_evals + b_st.m2p_evals > 0);
        let num: f64 = b_fmm
            .iter()
            .zip(b_exact.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let den: f64 = b_exact.iter().map(|y| y * y).sum::<f64>().sqrt();
        assert!(
            num / den < 1e-2,
            "bichromatic Gaussian rel err {}",
            num / den
        );

        let empty_pts = Array2::<f64>::zeros((0, 2));
        let empty_qt = QuadTree::build(empty_pts.view(), None, 4, 8).expect("empty");
        let (eo, est) = evaluate_dual_kernel_sum::<CentroidSummary, LinearVectorModel, _>(
            &empty_qt,
            &empty_qt,
            &[],
            &ker,
            DualKernelConfig::default(),
        )
        .expect("empty fmm");
        assert!(eo.is_empty() && est.p2p_evals == 0 && est.m2l_evals == 0);

        let one_pts = Array2::from_shape_vec((1, 2), vec![1.0, -2.0]).expect("one");
        let one_qt = QuadTree::build(one_pts.view(), None, 4, 8).expect("one qt");
        let (oo, _) = evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            &one_qt,
            &one_qt,
            &[3.0],
            &g_ker,
            DualKernelConfig {
                exclude_self: false,
                ..DualKernelConfig::default()
            },
        )
        .expect("one fmm");
        assert!((oo[0] - 3.0).abs() <= 1e-13);
    }

    #[test]
    fn dual_tree_b2_flat_and_parallel_frontier_match_oracles() {
        let mut rng = Rng(0x70A5_E301_C0DE_1234u64);
        let pts = rng.uniform_matrix(600, 3);
        let queries = rng.uniform_matrix(320, 3);
        let kd = KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            12,
            SplitRule::SlidingMidpoint,
        )
        .expect("kd");
        let q_kd = KdTree::build(
            queries.view(),
            LpMetric::Euclidean,
            12,
            SplitRule::SlidingMidpoint,
        )
        .expect("q_kd");
        let ct = CoverTree::build(pts.view(), GeneralMetric::Euclidean, 1.5).expect("ct");
        let gt = GreedyTree::build(pts.view(), GeneralMetric::Euclidean, 0).expect("gt");

        // Monochromatic exact k-NN (flat k=8 and heap k=40) vs single-tree exact oracle.
        for &k in &[8usize, 40usize] {
            let ref_knn = kd.query_knn(pts.view(), k + 1).expect("single knn");
            let cfg_ex = TraversalConfig {
                order: TraversalOrder::DepthFirst,
                pruning: true,
                eps: 0.0,
                exclude_self: true,
            };
            let (dt_kd, st_kd) = dual_tree_knn(&kd, &kd, k, cfg_ex).expect("dt kd");
            let (dt_ct, st_ct) = dual_tree_knn(&ct, &ct, k, cfg_ex).expect("dt ct");
            let (dt_gt, st_gt) = dual_tree_knn(&gt, &gt, k, cfg_ex).expect("dt gt");
            assert!(st_kd.prunes > 0 && st_ct.prunes > 0 && st_gt.prunes > 0);
            assert_eq!(st_kd.rounds, 1);
            for i in 0..600 {
                for j in 0..k {
                    let expected_d = ref_knn.distances[i * (k + 1) + j + 1];
                    assert!((dt_kd.distances[i * k + j] - expected_d).abs() <= 1e-11);
                    assert!((dt_ct.distances[i * k + j] - expected_d).abs() <= 1e-11);
                    assert!((dt_gt.distances[i * k + j] - expected_d).abs() <= 1e-11);
                }
            }
        }

        // Bichromatic k-NN (both exclude_self=false and exclude_self=true) + eps-approx check.
        let bi_ref = kd.query_knn(queries.view(), 6).expect("bi single");
        for &exclude_self in &[false, true] {
            let cfg = TraversalConfig {
                order: TraversalOrder::DepthFirst,
                pruning: true,
                eps: 0.0,
                exclude_self,
            };
            let (got, _) = dual_tree_knn(&q_kd, &kd, 6, cfg).expect("bi dt");
            if !exclude_self {
                assert_eq!(got.indices, bi_ref.indices);
                for (a, b) in got.distances.iter().zip(bi_ref.distances.iter()) {
                    assert!((a - b).abs() <= 1e-11);
                }
            } else {
                let (no_prune, _) = dual_tree_knn(
                    &q_kd,
                    &kd,
                    6,
                    TraversalConfig {
                        pruning: false,
                        ..cfg
                    },
                )
                .expect("bi no prune");
                assert_eq!(got.indices, no_prune.indices);
            }
        }

        // Eps-approximate dual-tree k-NN with B2 enabled must return k valid finite neighbors
        // satisfying d_approx <= (1 + eps) * d_exact.
        let eps = 0.25;
        let (approx_knn, _) = dual_tree_knn(
            &q_kd,
            &kd,
            6,
            TraversalConfig {
                order: TraversalOrder::DepthFirst,
                pruning: true,
                eps,
                exclude_self: false,
            },
        )
        .expect("eps dt");
        for i in 0..320 {
            for j in 0..6 {
                let d_got = approx_knn.distances[i * 6 + j];
                let d_ref = bi_ref.distances[i * 6 + j];
                assert!(d_got.is_finite() && approx_knn.indices[i * 6 + j] != NULL_NODE);
                assert!(d_got <= (1.0 + eps) * d_ref + 1e-11);
            }
        }

        // Dual-tree radius (n=600, hits parallel frontier) vs single-tree radius oracle.
        let rad = 2.8;
        let ref_rad = kd.query_radius(pts.view(), rad).expect("single rad");
        let (dt_rad, st_rad) = dual_tree_radius(
            &kd,
            &kd,
            rad,
            TraversalConfig {
                order: TraversalOrder::DepthFirst,
                pruning: true,
                eps: 0.0,
                exclude_self: false,
            },
        )
        .expect("dt rad");
        assert_eq!(st_rad.rounds, 1);
        assert_eq!(dt_rad.indptr, ref_rad.indptr);
        assert_eq!(dt_rad.indices, ref_rad.indices);

        // Dual-tree Boruvka MST (n=600 > 512, hits parallel rounds) vs Prim oracle.
        let prim = prim_mst_coords(pts.view(), &Euclidean).expect("prim");
        let mst_kd = dual_tree_mst(&kd, TraversalConfig::default()).expect("mst kd");
        let mst_ct = dual_tree_mst(&ct, TraversalConfig::default()).expect("mst ct");
        assert_eq!(mst_kd.edges.len(), 599);
        assert!((mst_kd.total_weight() - prim.total_weight()).abs() <= 1e-10);
        assert!((mst_ct.total_weight() - prim.total_weight()).abs() <= 1e-10);
    }

    #[test]
    fn greedy_builders_exact_approx_early_stop_and_high_spread() {
        let mut rng = Rng(0x6EEE_D704_ABCD_EF01u64);
        let pts = rng.uniform_matrix(650, 3);
        let queries = rng.uniform_matrix(40, 3);
        let kd = KdTree::build(
            pts.view(),
            LpMetric::Euclidean,
            12,
            SplitRule::SlidingMidpoint,
        )
        .expect("kd");
        let exp_knn = kd.query_knn(queries.view(), 8).expect("kd knn");
        let exp_knn_large = kd.query_knn(queries.view(), 40).expect("kd knn 40");
        let exp_rad = kd.query_radius(queries.view(), 3.5).expect("kd rad");

        // All three exact builders (`gonzalez`, `clarkson`, `fvm`) must satisfy exact greedy
        // permutation invariants and match exact k-NN (k=1, k=8, k=40) and radius oracles.
        let ref_perm = compute_greedy_permutation_with_options(
            pts.view(),
            GeneralMetric::Euclidean,
            7,
            GreedyBuildOptions {
                method: GreedyMethod::Gonzalez,
                ..GreedyBuildOptions::default()
            },
        )
        .expect("gonzalez perm");

        for method in [
            GreedyMethod::Auto,
            GreedyMethod::Gonzalez,
            GreedyMethod::Clarkson,
            GreedyMethod::Fvm,
        ] {
            let opts = GreedyBuildOptions {
                method,
                approx: 1.0,
                max_points: None,
                min_radius: None,
            };
            let tree =
                GreedyTree::build_with_options(pts.view(), GeneralMetric::Euclidean, 7, opts)
                    .expect("build exact");
            tree.verify_invariants().expect("invariants");
            let perm = tree.permutation();
            assert_eq!(perm.order.len(), 650);
            assert_eq!(perm.order[0], 7);
            for i in 1..650 {
                assert!(
                    (perm.radii[i] - ref_perm.radii[i]).abs() <= 1e-10,
                    "{method:?} radius mismatch at step {i}: {} vs {}",
                    perm.radii[i],
                    ref_perm.radii[i]
                );
            }
            for &k in &[1usize, 8usize, 40usize] {
                let got = tree.query_knn(queries.view(), k, 0.0).expect("knn");
                let expected = if k == 40 { &exp_knn_large } else { &exp_knn };
                for qi in 0..40 {
                    for j in 0..k {
                        let ej = expected.distances[qi * expected.k + j];
                        assert!((got.distances[qi * k + j] - ej).abs() <= 1e-11);
                    }
                }
            }
            let got_rad = tree.query_radius(queries.view(), 3.5).expect("rad");
            assert_eq!(got_rad.indptr, exp_rad.indptr);
            assert_eq!(got_rad.indices, exp_rad.indices);
        }

        // Approximate builders (`approx = 1.5`) must satisfy alpha-greedy bounds AND still
        // produce 100% exact k-NN when queried with `eps = 0.0`.
        for method in [GreedyMethod::Clarkson, GreedyMethod::Fvm] {
            let approx = 1.5;
            let opts = GreedyBuildOptions {
                method,
                approx,
                max_points: None,
                min_radius: None,
            };
            let tree =
                GreedyTree::build_with_options(pts.view(), GeneralMetric::Euclidean, 0, opts)
                    .expect("build approx");
            tree.verify_invariants().expect("approx invariants");
            let perm = tree.permutation();
            // Verify alpha-approximate Voronoi invariant on first 80 steps.
            for i in 1..80 {
                let pi = perm.order[i] as usize;
                let mut min_prev = f64::INFINITY;
                for &prev in &perm.order[..i] {
                    let d = Euclidean.distance(row_slice(&pts, pi), row_slice(&pts, prev as usize));
                    min_prev = min_prev.min(d);
                }
                assert!(
                    perm.radii[i] <= approx * min_prev + 1e-9,
                    "{method:?} approx bound failed at {i}: {} > {approx} * {min_prev}",
                    perm.radii[i]
                );
            }
            let got = tree
                .query_knn(queries.view(), 8, 0.0)
                .expect("approx tree exact knn");
            assert_eq!(got.indices, exp_knn.indices);
        }

        // Early stopping (`max_points` and `min_radius`) matches full prefix.
        for method in [
            GreedyMethod::Gonzalez,
            GreedyMethod::Clarkson,
            GreedyMethod::Fvm,
        ] {
            let p_cap = compute_greedy_permutation_with_options(
                pts.view(),
                GeneralMetric::Euclidean,
                7,
                GreedyBuildOptions {
                    method,
                    approx: 1.0,
                    max_points: Some(25),
                    min_radius: None,
                },
            )
            .expect("max_points");
            assert_eq!(p_cap.order.len(), 25);
            for i in 1..25 {
                assert!((p_cap.radii[i] - ref_perm.radii[i]).abs() <= 1e-10);
            }

            let cutoff = ref_perm.radii[20];
            let p_rad = compute_greedy_permutation_with_options(
                pts.view(),
                GeneralMetric::Euclidean,
                7,
                GreedyBuildOptions {
                    method,
                    approx: 1.0,
                    max_points: None,
                    min_radius: Some(cutoff),
                },
            )
            .expect("min_radius");
            assert!(p_rad.order.len() >= 21);
            assert!(p_rad.radii[1..].iter().all(|&r| r >= cutoff - 1e-12));
        }

        // High-spread stress test (Delta ~ 1e12, exponentially nested scales) via FVM.
        let mut spread_data = Vec::with_capacity(600 * 2);
        for level in 0..12 {
            let scale = 10.0_f64.powi(level - 6);
            for j in 0..50 {
                let angle = 2.0 * std::f64::consts::PI * (j as f64) / 50.0;
                spread_data.push(scale * angle.cos());
                spread_data.push(scale * angle.sin());
            }
        }
        let spread_pts = Array2::from_shape_vec((600, 2), spread_data).expect("spread");
        let fvm_spread = GreedyTree::build_with_options(
            spread_pts.view(),
            GeneralMetric::Euclidean,
            0,
            GreedyBuildOptions {
                method: GreedyMethod::Fvm,
                approx: 1.0,
                max_points: None,
                min_radius: None,
            },
        )
        .expect("fvm spread");
        fvm_spread.verify_invariants().expect("spread invariants");
    }

    #[test]
    fn prepared_metrics_and_large_k_sinks_match_exact_oracles() {
        use crate::metrics::{PreparedCoords, PreparedQuery};

        // 1. Haversine including identical and antipodal pairs.
        let geo = vec![
            0.0,
            0.0,
            0.0,
            std::f64::consts::PI,
            0.5,
            -1.2,
            0.5 + 1e-7,
            -1.2 - 1e-7,
            -1.4,
            2.9,
        ];
        let prep_hav = PreparedCoords::build(&GeneralMetric::Haversine, &geo, 5, 2);
        let mut pq = PreparedQuery::default();
        for i in 0..5 {
            let a = &geo[i * 2..(i + 1) * 2];
            prep_hav.prepare_query(a, &mut pq);
            for j in 0..5 {
                let b = &geo[j * 2..(j + 1) * 2];
                let exact = GeneralMetric::Haversine.coord_distance(a, b);
                let got_pair = prep_hav.dist_pair(i as PointId, &prep_hav, j as PointId);
                let got_q = prep_hav.dist_prepared_query(j as PointId, &pq);
                assert!(
                    (got_pair - exact).abs() <= 1e-12,
                    "hav pair {got_pair} vs {exact}"
                );
                assert!(
                    (got_q - exact).abs() <= 1e-12,
                    "hav query {got_q} vs {exact}"
                );
            }
        }

        // 2. Cosine, Hellinger, JensenShannon with zero rows, identical rows, and tiny deltas.
        let hists = vec![
            0.0, 0.0, 0.0, 0.0, // zero vector
            1.0, 2.0, 3.0, 4.0, // base
            1.0, 2.0, 3.0, 4.0, // duplicate
            1.001, 2.0, 2.999, 4.0, // tiny delta (Taylor branch in JS)
            5.0, 0.0, 0.0, 0.1, // sparse
            0.0, 0.0, 0.0, 0.0, // second zero vector
        ];
        for metric in [
            GeneralMetric::Cosine,
            GeneralMetric::Hellinger,
            GeneralMetric::JensenShannon,
        ] {
            let prep = PreparedCoords::build(&metric, &hists, 6, 4);
            for i in 0..6 {
                let a = &hists[i * 4..(i + 1) * 4];
                prep.prepare_query(a, &mut pq);
                for j in 0..6 {
                    let b = &hists[j * 4..(j + 1) * 4];
                    let exact = metric.coord_distance(a, b);
                    let got_pair = prep.dist_pair(i as PointId, &prep, j as PointId);
                    let got_q = prep.dist_prepared_query(j as PointId, &pq);
                    assert!(
                        (got_pair - exact).abs() <= 1e-12,
                        "{} pair {got_pair} vs {exact}",
                        metric.name()
                    );
                    assert!(
                        (got_q - exact).abs() <= 1e-12,
                        "{} query {got_q} vs {exact}",
                        metric.name()
                    );
                }
            }
        }

        // 3. CoverTree & QuadTree large-k (> 32) heap fallback + duplicate points exactness.
        let mut rng = Rng(0xABCD_1234u64);
        let mut pts = rng.uniform_matrix(80, 2);
        // Inject exact duplicates.
        for j in 0..2 {
            pts[[5, j]] = pts[[0, j]];
            pts[[6, j]] = pts[[0, j]];
            pts[[40, j]] = pts[[10, j]];
        }
        let queries = rng.uniform_matrix(12, 2);
        let exp = brute_knn(&pts, &queries, 40, &Euclidean);
        let ct = CoverTree::build(pts.view(), GeneralMetric::Euclidean, 1.3).expect("ct");
        ct.verify_invariants().expect("ct inv");
        let ct_res = ct.query_knn(queries.view(), 40).expect("ct k40");
        let qt = QuadTree::build(pts.view(), None, 8, 24).expect("qt");
        let qt_res = qt.query_knn(queries.view(), 40).expect("qt k40");
        for (g, e) in ct_res.distances.iter().zip(exp.distances.iter()) {
            assert!((g - e).abs() <= 1e-11);
        }
        for (g, e) in qt_res.distances.iter().zip(exp.distances.iter()) {
            assert!((g - e).abs() <= 1e-11);
        }
    }

    #[test]
    fn kdtree_compact_kernels_radius_means_and_sums_match_oracle() {
        let mut rng = Rng(0x51A7_BEEFu64);
        let kernels = [
            CompactKernel::Uniform,
            CompactKernel::Triangular,
            CompactKernel::Epanechnikov,
            CompactKernel::Biweight,
            CompactKernel::Triweight,
            CompactKernel::Tricube,
            CompactKernel::Cosine,
        ];
        for &dim in &[1usize, 2, 4] {
            let pts = rng.uniform_matrix(90, dim);
            let queries = rng.uniform_matrix(15, dim);
            let weights: Vec<f64> = (0..90).map(|i| (i as f64 * 0.13).sin()).collect();
            let radius = if dim == 1 { 4.0 } else { 9.0 };
            for metric in [LpMetric::Euclidean, LpMetric::Manhattan] {
                let mut tree =
                    KdTree::build(pts.view(), metric, 8, SplitRule::SlidingMidpoint).expect("kd");
                tree.compact(TreeLayout::Veb);
                for &kern in &kernels {
                    let (means, wsums) = tree
                        .radius_means(queries.view(), radius, kern)
                        .expect("means");
                    let ksums = tree
                        .radius_kernel_sum(queries.view(), radius, kern, Some(&weights))
                        .expect("ksums");
                    for qi in 0..queries.nrows() {
                        let q = row_slice(&queries, qi);
                        let mut acc = vec![0.0_f64; dim];
                        let mut w_tot = 0.0_f64;
                        let mut w_sum_sig = 0.0_f64;
                        for (pi, &wp) in weights.iter().enumerate() {
                            let p = row_slice(&pts, pi);
                            let d = metric.distance(q, p);
                            if d <= radius {
                                let kv = kern.eval_u(d / radius);
                                w_tot += kv;
                                for j in 0..dim {
                                    acc[j] += kv * p[j];
                                }
                                w_sum_sig += wp * kv;
                            }
                        }
                        assert!((wsums[qi] - w_tot).abs() <= 1e-10);
                        assert!((ksums[qi] - w_sum_sig).abs() <= 1e-10);
                        for j in 0..dim {
                            let exp_m = if w_tot > 0.0 { acc[j] / w_tot } else { q[j] };
                            assert!((means[qi * dim + j] - exp_m).abs() <= 1e-10);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn validation_tombstone_reuse_cover_layouts_and_quadtree_eps() {
        // 1. Precomputed::from_square rejects asymmetric and non-zero-diagonal matrices.
        assert!(Precomputed::from_square(2, &[0.5, 1.0, 1.0, 0.0]).is_err());
        assert!(Precomputed::from_square(2, &[0.0, 1.0, 2.0, 0.0]).is_err());
        assert!(Precomputed::from_square(2, &[0.0, 1.0, 1.0, 0.0]).is_ok());

        // 2. SpatialBTree reuses freed slots under churn and clears storage when emptied.
        let mut sbt =
            SpatialBTree::build(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], None, 8)
                .expect("sbt");
        assert_eq!(sbt.remove(&[1, 2]), vec![true, true]);
        let reused = sbt.insert(&[[1.5, 1.5], [2.5, 2.5]]).expect("reinsert");
        let mut sorted_reused = reused.clone();
        sorted_reused.sort_unstable();
        assert_eq!(sorted_reused, vec![1, 2]);
        assert_eq!(sbt.len(), 4);
        assert_eq!(sbt.remove(&[0, 1, 2, 3]), vec![true, true, true, true]);
        assert!(sbt.is_empty());
        assert_eq!(sbt.insert(&[[5.0, 5.0]]).expect("fresh"), vec![0]);

        // 3. CoverTree::compact_layout works for Dfs/Bfs/Veb and stays dynamically mutable.
        let mut rng = Rng(0xC0FE_BABEu64);
        let pts = rng.uniform_matrix(80, 3);
        let queries = rng.uniform_matrix(12, 3);
        let mut ct = CoverTree::build(pts.view(), GeneralMetric::Euclidean, 1.3).expect("ct");
        let exact = ct.query_knn(queries.view(), 5).expect("ct exact");
        for layout in [TreeLayout::Veb, TreeLayout::Bfs, TreeLayout::Dfs] {
            ct.compact_layout(layout);
            assert_eq!(ct.layout(), layout);
            ct.verify_invariants().expect("ct inv after layout");
            let got = ct.query_knn(queries.view(), 5).expect("ct knn");
            assert_eq!(got.indices, exact.indices);
        }
        ct.compact_layout(TreeLayout::Veb);
        let extra = rng.uniform_matrix(4, 3);
        let inserted = ct.insert(extra.view()).expect("insert after veb");
        assert_eq!(inserted.len(), 4);
        ct.verify_invariants().expect("inv after insert");

        // 4. QuadTree::query_knn_approx obeys (1 + eps) guarantee and rejects invalid eps.
        let pts2 = rng.uniform_matrix(120, 2);
        let q2 = rng.uniform_matrix(20, 2);
        let qt = QuadTree::build(pts2.view(), None, 8, 24).expect("qt");
        let q_exact = qt.query_knn(q2.view(), 5).expect("qt exact");
        let q_approx = qt.query_knn_approx(q2.view(), 5, 0.25).expect("qt approx");
        for (a, e) in q_approx.distances.iter().zip(q_exact.distances.iter()) {
            assert!(*a <= *e * 1.25 + 1e-11);
        }
        assert!(qt.query_knn_approx(q2.view(), 5, -0.1).is_err());
    }
}
