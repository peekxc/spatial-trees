// Zero-dependency Node ESM smoke & parity suite covering all 9 WASM submodules.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const distRoot = path.resolve(process.argv[2] ?? "packages/spatial_trees/dist");

async function loadSubmodule(name) {
  const dir = path.join(distRoot, name);
  const jsUrl = pathToFileURL(path.join(dir, "spatial_trees_wasm.js")).href;
  const wasmBytes = fs.readFileSync(path.join(dir, "spatial_trees_wasm_bg.wasm"));
  const mod = await import(jsUrl);
  mod.initSync({ module: wasmBytes });
  return mod;
}

const pts2d = new Float64Array([
  0.0, 0.0,
  1.0, 0.0,
  0.0, 1.0,
  1.0, 1.0,
  3.0, 3.0,
  3.5, 3.2,
]);

// 1. kdtree
{
  const { KdTree } = await loadSubmodule("kdtree");
  const kd = new KdTree(pts2d, 2);
  assert.equal(kd.n_points, 6);
  kd.compact("veb");
  const knn = kd.query_knn(new Float64Array([0.1, 0.05]), 2);
  assert.deepEqual(Array.from(knn.indices()), [0, 1]);
  assert.ok(knn.distances()[0] < 0.12);
  const box = kd.query_box(new Float64Array([-0.1, -0.1]), new Float64Array([1.1, 1.1]));
  assert.deepEqual(Array.from(box), [0, 1, 2, 3]);
  const ks = kd.radius_kernel_sum(new Float64Array([0.0, 0.0]), 1.1, "uniform", undefined);
  assert.equal(ks[0], 3);
  knn.free();
  kd.free();
}

// 2. quadtree
{
  const { QuadTree } = await loadSubmodule("quadtree");
  const qt = new QuadTree(pts2d);
  assert.equal(qt.n_points, 6);
  const knn = qt.query_knn(new Float64Array([3.4, 3.1]), 2);
  assert.deepEqual(Array.from(knn.indices()), [5, 4]);
  const box = qt.query_box(2.5, 2.5, 4.0, 4.0);
  assert.deepEqual(Array.from(box), [4, 5]);
  knn.free();
  qt.free();
}

// 3. kernels
{
  const { QuadTree } = await loadSubmodule("kernels");
  const qt = new QuadTree(pts2d);
  const bh0 = qt.barnes_hut("gaussian", 0, 0.0, 1.0, undefined, true);
  const dk0 = qt.dual_kernel_sum("gaussian", 0, 0.0, 1.0, undefined, true, 4);
  const vBh = bh0.values();
  const vDk = dk0.values();
  assert.equal(vBh.length, 6);
  for (let i = 0; i < 6; i++) {
    assert.ok(Math.abs(vBh[i] - vDk[i]) < 1e-10, `kernel mismatch at ${i}`);
  }
  bh0.free();
  dk0.free();
  qt.free();
}

// 4. metric-trees (CoverTree, GreedyTree, NNDescent)
{
  const { CoverTree, GreedyTree, NNDescent } = await loadSubmodule("metric-trees");
  const ct = new CoverTree(pts2d, 2);
  const ctKnn = ct.query_knn(new Float64Array([0.0, 0.0]), 2);
  assert.equal(ctKnn.indices()[0], 0);
  assert.equal(ctKnn.distances()[0], 0);
  ctKnn.free();
  ct.free();

  // Precomputed CoverTree symmetry check (must reject asymmetric matrix)
  assert.throws(() => CoverTree.from_square(new Float64Array([0, 1, 2, 0]), 2));

  const gt = new GreedyTree(pts2d, 2);
  gt.compact("veb");
  assert.equal(gt.prefix_net(3).length, 3);
  gt.free();

  const nn = new NNDescent(pts2d, 2, 3);
  const ng = nn.neighbor_graph();
  assert.equal(ng.indices().length, 6 * 3);
  ng.free();
  nn.free();
}

// 5. wspd (SplitTree + Wspd)
{
  const { SplitTree, Wspd } = await loadSubmodule("wspd");
  const st = new SplitTree(pts2d, 2);
  assert.equal(st.n_points, 6);
  const sp = st.spanner(2.0, "greedy");
  assert.ok(sp.n_edges >= 5);
  const wspd = Wspd.from_split_tree(st, 2.5);
  assert.ok(wspd.n_pairs > 0);
  sp.free();
  wspd.free();
  st.free();
}

// 6. mst (Dual-Tree Boruvka + Prim + Mutual Reachability)
{
  const { mst, prim_mst, mst_mutual_reachability } = await loadSubmodule("mst");
  const m1 = mst(pts2d, 2);
  const m2 = prim_mst(pts2d, 2);
  assert.equal(m1.n_edges, 5);
  assert.ok(Math.abs(m1.total_weight - m2.total_weight) < 1e-10);
  const mr = mst_mutual_reachability(pts2d, 2, 2);
  assert.equal(mr.n_edges, 5);
  assert.equal(mr.core_distances().length, 6);
  m1.free();
  m2.free();
  mr.free();
}

// 7. segment-tree (SegmentTree, IntervalTree, Klee 2D)
{
  const { SegmentTree, IntervalTree, union_area_2d, union_perimeter_2d } =
    await loadSubmodule("segment-tree");
  const st = new SegmentTree(new Float64Array([1, 2, 3, 4]), "sum");
  assert.equal(st.query(1, 4), 9);
  st.free();

  const it = new IntervalTree(new Float64Array([0, 3, 2, 5, 4, 8]));
  assert.deepEqual(Array.from(it.stab(2.5)), [0, 1]);
  it.free();

  const rects = new Float64Array([0, 0, 2, 2, 1, 1, 3, 3]);
  assert.ok(Math.abs(union_area_2d(rects) - 7.0) < 1e-12);
  assert.ok(Math.abs(union_perimeter_2d(rects) - 12.0) < 1e-12);
}

// 8. btree (BTree, SpatialBTree with tombstone reuse, Morton/Hilbert)
{
  const { BTree, SpatialBTree, morton_encode_2d, hilbert_encode_2d } =
    await loadSubmodule("btree");
  const bt = new BTree(new Float64Array([5.0, 1.0, 3.0]));
  assert.equal(bt.len, 3);
  assert.equal(bt.select(1), 3.0);
  bt.free();

  const sbt = new SpatialBTree(pts2d);
  assert.equal(sbt.n_points, 6);
  assert.equal(sbt.remove(1), true);
  assert.equal(sbt.remove(1), false);
  const reused = sbt.insert(0.5, 0.5);
  assert.equal(reused, 1);
  assert.equal(sbt.n_points, 6);
  assert.equal(morton_encode_2d(new Uint32Array([1, 2]), new Uint32Array([3, 4])).length, 2);
  assert.equal(hilbert_encode_2d(new Uint32Array([1, 2]), new Uint32Array([3, 4]), 8).length, 2);
  sbt.free();
}

// 9. all (combined bundle sanity)
{
  const mod = await loadSubmodule("all");
  const kd = new mod.KdTree(pts2d, 2);
  const res = kd.mst();
  assert.equal(res.n_edges, 5);
  res.free();
  kd.free();
}

console.log(`WASM smoke suite passed across all 9 submodules in ${distRoot}`);
