//! PyO3 extension module exposing `spatial_trees-core` to Python as `spatial_trees._core`.

mod btree;
mod convert;
mod covertree;
mod dual_tree;
mod greedy_tree;
mod kdtree;
mod nn_descent;
mod quadtree;
mod segment_tree;
mod split_tree;
mod wspd;

use pyo3::prelude::*;

#[pyfunction]
fn has_parallel() -> bool {
    spatial_trees_core::has_parallel()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<kdtree::PyKdTree>()?;
    m.add_class::<covertree::PyCoverTree>()?;
    m.add_class::<greedy_tree::PyGreedyTree>()?;
    m.add_class::<split_tree::PySplitTree>()?;
    m.add_class::<wspd::PyWspd>()?;
    m.add_class::<quadtree::PyQuadTree>()?;
    m.add_class::<nn_descent::PyNNDescent>()?;
    m.add_class::<segment_tree::PySegmentTree>()?;
    m.add_class::<segment_tree::PyIntervalTree>()?;
    m.add_class::<btree::PyBTree>()?;
    m.add_class::<btree::PySpatialBTree>()?;
    m.add_function(wrap_pyfunction!(btree::py_morton_encode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_morton_decode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_morton_encode_3d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_morton_decode_3d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_hilbert_encode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(btree::py_hilbert_decode_2d, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::py_dual_tree_knn, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::py_dual_tree_radius, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::py_dual_tree_mst, m)?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::py_dual_tree_mutual_reachability_mst,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_quadtree_kernel_sum_vector,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        dual_tree::dual_quadtree_kernel_sum_scalar,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(greedy_tree::py_greedy_permutation, m)?)?;
    m.add_function(wrap_pyfunction!(wspd::py_wspd_build_spanner, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_coords_mst, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_square_mst, m)?)?;
    m.add_function(wrap_pyfunction!(dual_tree::prim_condensed_mst, m)?)?;
    m.add_function(wrap_pyfunction!(has_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(segment_tree::py_union_area_2d, m)?)?;
    m.add_function(wrap_pyfunction!(segment_tree::py_union_perimeter_2d, m)?)?;
    Ok(())
}
