# `spatial-trees` (WebAssembly)

Tree-shakable WebAssembly bindings for [`spatial_trees-core`](https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-core).

Because JavaScript bundlers cannot dead-code-eliminate individual functions inside a precompiled `.wasm` binary, `spatial-trees` publishes each logical tree family as an independent ES module subpath with its own lean `.wasm` binary and TypeScript definitions.

## Tree-Shakable Subpath Imports

```js
// Load only KdTree (~40 KB gzip) instead of the entire suite
import init, { KdTree } from "spatial-trees/kdtree";

await init();
const pts = new Float64Array([0, 0, 1, 0, 0, 1, 2, 2]);
const tree = new KdTree(pts, 2);
const knn = tree.query_knn(new Float64Array([0.1, 0.2]), 2);
console.log(knn.indices(), knn.distances());
knn.free();
tree.free();
```

| Subpath | Exported Symbols |
|---|---|
| `spatial-trees/segment-tree` | `SegmentTree`, `IntervalTree`, `union_area_2d`, `union_perimeter_2d` |
| `spatial-trees/btree` | `BTree`, `SpatialBTree`, `morton_encode_2d`, `hilbert_encode_2d` |
| `spatial-trees/kdtree` | `KdTree` |
| `spatial-trees/quadtree` | `QuadTree` (spatial box / k-NN / radius queries) |
| `spatial-trees/kernels` | `QuadTree` + Barnes-Hut + Dual-Tree Taylor FMM (8 planar kernels) |
| `spatial-trees/metric-trees` | `CoverTree`, `GreedyTree`, `NNDescent` |
| `spatial-trees/wspd` | `SplitTree`, `Wspd` (shared zero-copy `Arc` heap) |
| `spatial-trees/mst` | `mst`, `mst_mutual_reachability`, `prim_mst` |
| `spatial-trees` | Combined bundle including `structure_flat()` visualization snapshots |

## Building Locally

```bash
just wasm-build-submodules packages/spatial_trees/dist npm
```
