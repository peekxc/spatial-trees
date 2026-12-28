//! Cache-oblivious van Emde Boas (vEB) and breadth-first tree arena compaction layouts.
//!
//! Given any static rooted tree stored in a contiguous arena, these $O(n)$ layout passes
//! compute a permutation mapping old node IDs to new contiguous arena slots while keeping
//! the root at index `0`. The recursive vEB layout (Prokop 1999; Bender, Demaine, &
//! Farach-Colton 2000) minimizes cache misses along root-to-leaf paths for any unknown
//! cache-line size $B$.

use std::collections::VecDeque;

use crate::types::{NULL_NODE, NodeId, TreeError};

/// Contiguous node ordering strategy for static tree arenas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TreeLayout {
    /// Standard depth-first preorder layout produced during top-down construction.
    #[default]
    Dfs,
    /// Breadth-first (level-order) contiguous layout.
    Bfs,
    /// Recursive cache-oblivious van Emde Boas (vEB) contiguous layout.
    Veb,
}

impl TreeLayout {
    /// Parses a canonical layout name (`"dfs"`, `"bfs"`, or `"veb"`).
    pub fn from_name(name: &str) -> Result<Self, TreeError> {
        match name {
            "dfs" => Ok(Self::Dfs),
            "bfs" => Ok(Self::Bfs),
            "veb" => Ok(Self::Veb),
            other => Err(TreeError::InvalidParameter(format!(
                "layout must be 'dfs', 'bfs', or 'veb', got '{other}'"
            ))),
        }
    }

    /// Returns the canonical lowercase layout identifier.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Dfs => "dfs",
            Self::Bfs => "bfs",
            Self::Veb => "veb",
        }
    }
}

/// Computes a breadth-first permutation `new_to_old` starting at `root` (mapped to `0`).
pub fn compute_bfs_order<F>(root: NodeId, n_nodes: usize, mut push_children: F) -> Vec<NodeId>
where
    F: FnMut(NodeId, &mut Vec<NodeId>),
{
    if root == NULL_NODE || n_nodes == 0 {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(n_nodes);
    let mut queue = VecDeque::with_capacity(n_nodes);
    let mut child_buf = Vec::with_capacity(4);
    queue.push_back(root);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        child_buf.clear();
        push_children(u, &mut child_buf);
        for &c in &child_buf {
            if c != NULL_NODE {
                queue.push_back(c);
            }
        }
    }
    order
}

/// Computes a cache-oblivious recursive van Emde Boas permutation `new_to_old` in $O(n)$ time.
///
/// For any subtree of height $h > 0$, splits at relative depth $\lfloor h / 2 \rfloor$,
/// recursively packing the top subtree contiguously followed by each bottom subtree.
/// Uses flat CSR child slices and a single shared scratch stack (zero per-node `Vec` allocations).
pub fn compute_veb_order<F>(root: NodeId, n_nodes: usize, mut push_children: F) -> Vec<NodeId>
where
    F: FnMut(NodeId, &mut Vec<NodeId>),
{
    if root == NULL_NODE || n_nodes == 0 {
        return Vec::new();
    }
    // Collect adjacency lists once into flat CSR arrays so height computation and splits stay O(n)
    // with O(1) heap allocations instead of O(n) per-node Vecs.
    let mut child_begin = vec![0u32; n_nodes];
    let mut child_end = vec![0u32; n_nodes];
    let mut child_ids = Vec::with_capacity(n_nodes);
    let mut postorder = Vec::with_capacity(n_nodes);
    let mut stack = Vec::with_capacity(n_nodes.min(128));
    stack.push((root, false));
    let mut child_buf = Vec::with_capacity(4);
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            postorder.push(u);
            continue;
        }
        stack.push((u, true));
        child_buf.clear();
        push_children(u, &mut child_buf);
        let u_idx = u as usize;
        let start = child_ids.len() as u32;
        for &c in &child_buf {
            if c != NULL_NODE {
                child_ids.push(c);
            }
        }
        let end = child_ids.len() as u32;
        child_begin[u_idx] = start;
        child_end[u_idx] = end;
        for &c in child_ids[start as usize..end as usize].iter().rev() {
            stack.push((c, false));
        }
    }
    drop(stack);
    drop(child_buf);

    let mut heights = vec![0u32; n_nodes];
    for &u in &postorder {
        let u_idx = u as usize;
        let mut h = 0u32;
        for &c in &child_ids[child_begin[u_idx] as usize..child_end[u_idx] as usize] {
            h = h.max(heights[c as usize] + 1);
        }
        heights[u_idx] = h;
    }
    drop(postorder);

    let mut order = Vec::with_capacity(n_nodes);
    let mut bottom_stack = Vec::with_capacity(n_nodes.min(256));
    veb_emit(
        root,
        heights[root as usize],
        &child_begin,
        &child_end,
        &child_ids,
        &heights,
        &mut bottom_stack,
        &mut order,
    );
    order
}

/// Applies the permutation `slice_after[i] = slice_before[new_to_old[i]]` in place in $O(n)$ time
/// and $O(1)$ extra space, consuming `new_to_old` as visited sentinels.
pub(crate) fn permute_in_place<T>(slice: &mut [T], new_to_old: &mut [NodeId]) {
    debug_assert_eq!(slice.len(), new_to_old.len());
    for start in 0..slice.len() {
        let first = new_to_old[start];
        if first == NULL_NODE {
            continue;
        }
        new_to_old[start] = NULL_NODE;
        let mut cur = start;
        let mut src = first as usize;
        while src != start {
            slice.swap(cur, src);
            cur = src;
            let next = new_to_old[cur];
            debug_assert_ne!(
                next, NULL_NODE,
                "invalid permutation passed to permute_in_place"
            );
            new_to_old[cur] = NULL_NODE;
            src = next as usize;
        }
    }
}

/// Internal trait for binary tree arena nodes storing `(left, right)` child indices so
/// [`compact_lr_arena`] can reorder any binary spatial tree arena in place.
pub(crate) trait BinaryArenaNode {
    fn is_leaf_node(&self) -> bool;
    fn left_child(&self) -> NodeId;
    fn right_child(&self) -> NodeId;
    fn set_children(&mut self, left: NodeId, right: NodeId);
}

/// Reorders a [`BinaryArenaNode`] slice in place into `layout` (`Dfs`, `Bfs`, or `Veb`).
pub(crate) fn compact_lr_arena<N: BinaryArenaNode>(nodes: &mut [N], layout: TreeLayout) {
    compact_binary_arena(
        nodes,
        layout,
        |node| {
            if node.is_leaf_node() {
                (NULL_NODE, NULL_NODE)
            } else {
                (node.left_child(), node.right_child())
            }
        },
        |node, old_to_new| {
            if !node.is_leaf_node() {
                let l = old_to_new[node.left_child() as usize];
                let r = old_to_new[node.right_child() as usize];
                node.set_children(l, r);
            }
        },
    );
}

/// Reorders a binary-tree node arena in place into `layout` (`Dfs`, `Bfs`, or `Veb`) in $O(n)$
/// time, remapping internal child indices via `remap_children` before permuting `nodes`.
pub(crate) fn compact_binary_arena<N>(
    nodes: &mut [N],
    layout: TreeLayout,
    mut children: impl FnMut(&N) -> (NodeId, NodeId),
    mut remap_children: impl FnMut(&mut N, &[NodeId]),
) {
    let n_nodes = nodes.len();
    if n_nodes <= 1 {
        return;
    }
    let mut new_to_old = match layout {
        TreeLayout::Dfs => {
            let mut order = Vec::with_capacity(n_nodes);
            let mut stack = vec![0u32];
            while let Some(u) = stack.pop() {
                order.push(u);
                let (l, r) = children(&nodes[u as usize]);
                if r != NULL_NODE {
                    stack.push(r);
                }
                if l != NULL_NODE {
                    stack.push(l);
                }
            }
            order
        }
        TreeLayout::Bfs => compute_bfs_order(0, n_nodes, |u, out| {
            let (l, r) = children(&nodes[u as usize]);
            if l != NULL_NODE {
                out.push(l);
            }
            if r != NULL_NODE {
                out.push(r);
            }
        }),
        TreeLayout::Veb => compute_veb_order(0, n_nodes, |u, out| {
            let (l, r) = children(&nodes[u as usize]);
            if l != NULL_NODE {
                out.push(l);
            }
            if r != NULL_NODE {
                out.push(r);
            }
        }),
    };

    let mut old_to_new = vec![NULL_NODE; n_nodes];
    for (new_id, &old_id) in new_to_old.iter().enumerate() {
        old_to_new[old_id as usize] = new_id as NodeId;
    }
    for node in nodes.iter_mut() {
        remap_children(node, &old_to_new);
    }
    drop(old_to_new);
    permute_in_place(nodes, &mut new_to_old);
}

#[allow(clippy::too_many_arguments)]
fn veb_emit(
    root: NodeId,
    max_rel_depth: u32,
    child_begin: &[u32],
    child_end: &[u32],
    child_ids: &[NodeId],
    heights: &[u32],
    bottom_stack: &mut Vec<NodeId>,
    order: &mut Vec<NodeId>,
) {
    let r_idx = root as usize;
    if max_rel_depth == 0 || child_begin[r_idx] == child_end[r_idx] {
        order.push(root);
        return;
    }
    let top_depth = max_rel_depth / 2;
    // Emit top subtree (relative depth 0..=top_depth) recursively in vEB order.
    veb_emit(
        root,
        top_depth,
        child_begin,
        child_end,
        child_ids,
        heights,
        bottom_stack,
        order,
    );

    // Collect roots of bottom subtrees onto the shared stack (zero per-call heap allocations).
    let stack_start = bottom_stack.len();
    collect_at_depth(
        root,
        0,
        top_depth,
        child_begin,
        child_end,
        child_ids,
        bottom_stack,
    );
    let stack_end = bottom_stack.len();

    let rem_depth = max_rel_depth - top_depth - 1;
    for idx in stack_start..stack_end {
        let b_root = bottom_stack[idx];
        let h_sub = heights[b_root as usize].min(rem_depth);
        veb_emit(
            b_root,
            h_sub,
            child_begin,
            child_end,
            child_ids,
            heights,
            bottom_stack,
            order,
        );
    }
    bottom_stack.truncate(stack_start);
}

fn collect_at_depth(
    u: NodeId,
    cur_depth: u32,
    target_depth: u32,
    child_begin: &[u32],
    child_end: &[u32],
    child_ids: &[NodeId],
    out: &mut Vec<NodeId>,
) {
    let u_idx = u as usize;
    let slice = &child_ids[child_begin[u_idx] as usize..child_end[u_idx] as usize];
    if cur_depth == target_depth {
        out.extend_from_slice(slice);
        return;
    }
    for &c in slice {
        collect_at_depth(
            c,
            cur_depth + 1,
            target_depth,
            child_begin,
            child_end,
            child_ids,
            out,
        );
    }
}
