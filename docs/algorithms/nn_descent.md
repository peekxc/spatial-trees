# NN-Descent

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/nn_descent.rs" title="Rust module spatial_trees_core::nn_descent"><span class="mt-badge-key">rust</span><span class="mt-badge-val">nn_descent</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/metric-trees (59.5 KB gz)"><span class="mt-badge-key">wasm/metric-trees</span><span class="mt-badge-val">59.5 KB gz</span></a>
</p>

**NN-Descent**[^1] constructs an approximate $k$-nearest-neighbor graph over a finite metric space $(X, d)$ by iterating the local heuristic that *a neighbor of a neighbor is likely a neighbor*. Starting from an initial directed $k$-NN graph $G^{(0)}$, each round partitions each vertex's forward and reverse neighbors into newly added vertices $N(u)$ and previously joined vertices $O(u)$ and evaluates the local join

$$
\bigl\{\, (p, q) : p, q \in N(u),\; p < q \,\bigr\} \;\cup\; \bigl\{\, (p, q) : p \in N(u),\; q \in O(u) \,\bigr\},
$$

updating both endpoints' size-$k$ neighbor heaps until the fraction of accepted updates falls below $\delta \in [0, 1]$. For coordinate spaces, [NNDescent][spatial_trees.nn_descent.NNDescent] seeds $G^{(0)}$ using a forest of shallow **random-projection (RP) trees**[^2] and prunes the converged graph with a **relative-neighborhood (RNG) occlusion rule**[^3] to enable fast out-of-sample greedy beam search.

??? info "Graph diversification and greedy beam search"
    After NN-Descent converges, each vertex $u$ scans its neighbors $v_1, \dots, v_k$ in ascending distance order and drops an edge $(u, v)$ whenever an already-retained closer neighbor $w$ satisfies

    $$
    d(u, w) < d(u, v) \quad \text{and} \quad d(w, v) < d(u, v).
    $$

    Reverse edges are then added and out-degrees are capped at $\lceil \gamma k \rceil$ (`pruning_degree_multiplier`). Given a query $q$, `query_knn(q, k, epsilon)` routes $q$ through the RP-tree forest to seed a best-first frontier and expands candidates while their distance remains within $(1 + \varepsilon)$ of the current $k$-th best distance.

## Building an approximate $k$-NN graph

Construct an [NNDescent][spatial_trees.nn_descent.NNDescent] index on any coordinate array to obtain both the approximate non-self neighbor graph (`neighbor_graph()`) and a queryable out-of-sample search index (`query_knn()`). When only the graph is needed, [nn_descent][spatial_trees.nn_descent.nn_descent] returns the [KnnResult][spatial_trees.types.KnnResult] directly.

```python exec="on" source="material-block" session="nnd-2d"
import numpy as np
from spatial_trees import KdTree, NNDescent

rng = np.random.default_rng(7)
pts = np.vstack(
    [
        rng.normal(loc=[-3.0, 0.0], scale=0.65, size=(45, 2)),
        rng.normal(loc=[3.0, 0.5], scale=0.65, size=(45, 2)),
        rng.normal(loc=[0.0, 4.0], scale=0.65, size=(45, 2)),
    ]
)
index = NNDescent(pts, n_neighbors=10, seed=42)
graph = index.neighbor_graph()

exact = KdTree(pts).query_knn(pts, k=11).indices[:, 1:]
recall = np.mean([len(set(e) & set(a)) / 10.0 for e, a in zip(exact, graph.indices)])
print(
    f"recall@10={recall:.3f}, iters={index.stats.iterations}, "
    f"search_edges={index.stats.search_graph_edges}"
)
```

The diagram below draws the converged $k$-NN graph (blue) overlaid with the RNG-diversified search graph (crimson) beside the search-graph out-degree distribution.

```python exec="on" html="1" session="nnd-2d"
from spatial_trees import to_svg  # markdown-exec: hide

print(to_svg(index, width=720, height=280))
```

## High-dimensional search and general metrics

Unlike coordinate-partitioning trees whose box bounds weaken as ambient dimension grows, NN-Descent operates purely through pairwise distances and local graph neighborhoods—scaling cleanly to higher-dimensional embeddings across Euclidean, $L_p$, angular (`"cosine"`), statistical (`"hellinger"`, `"jensen_shannon"`), and precomputed metric spaces.

=== "High-D Euclidean"

    ```python exec="on" source="material-block" session="nnd-hd"
    import numpy as np
    from spatial_trees import KdTree, NNDescent

    rng = np.random.default_rng(12)
    X = rng.normal(size=(500, 32))
    Q = rng.normal(size=(40, 32))

    idx = NNDescent(X, n_neighbors=15, seed=7)
    approx = idx.query_knn(Q, k=10, epsilon=0.2)
    exact = KdTree(X).query_knn(Q, k=10)
    recall = np.mean([len(set(e) & set(a)) / 10.0 for e, a in zip(exact.indices, approx.indices)])
    print(f"32D query recall@10={recall:.3f}, evals={idx.stats.distance_evals}")
    ```

=== "Cosine embeddings"

    ```python exec="on" source="material-block" session="nnd-cos"
    import numpy as np
    from spatial_trees import CoverTree, NNDescent

    rng = np.random.default_rng(13)
    X = rng.normal(size=(400, 24))
    Q = rng.normal(size=(30, 24))

    idx = NNDescent(X, n_neighbors=15, metric="cosine", seed=7)
    approx = idx.query_knn(Q, k=8, epsilon=0.2)
    exact = CoverTree(X, metric="cosine").query_knn(Q, k=8)
    recall = np.mean([len(set(e) & set(a)) / 8.0 for e, a in zip(exact.indices, approx.indices)])
    print(f"24D cosine recall@8={recall:.3f}, rp_trees={idx.stats.n_trees}")
    ```

=== "Precomputed matrix"

    ```python exec="on" source="material-block" session="nnd-pre"
    import numpy as np
    from spatial_trees import NNDescent

    rng = np.random.default_rng(14)
    pts = rng.normal(size=(150, 4))
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], ord=1, axis=2)

    idx = NNDescent.from_precomputed(dmat, n_neighbors=10, seed=7)
    graph = idx.neighbor_graph()
    exact = np.argsort(dmat, axis=1)[:, 1:11]
    recall = np.mean([len(set(e) & set(a)) / 10.0 for e, a in zip(exact, graph.indices)])
    print(f"precomputed L1 recall@10={recall:.3f}, shape={graph.indices.shape}")
    ```

## Tuning recall and speed

Three parameters govern the accuracy-latency trade-off:

- `n_neighbors`: Larger build degree improves both graph recall and beam-search connectivity at linear memory cost.
- `max_candidates` and `delta`: Increasing `max_candidates` or lowering `delta` runs more local-join comparisons during construction.
- `epsilon` in `query_knn(queries, k, epsilon=0.1)`: Raising `epsilon` widens the greedy beam frontier for higher out-of-sample recall without rebuilding the index.

When compiled with `--features parallel`, both the per-iteration local joins and batch `query_knn` calls execute in parallel across Rayon worker threads.

## Operations

| Name | Operation | Function |
|---|---|---|
| Construct index | Build RP-tree forest, NN-Descent graph, and diversified search graph | [NNDescent][spatial_trees.nn_descent.NNDescent] |
| Precomputed graph | Build approximate $k$-NN graph from square or condensed distances | [NNDescent.from_precomputed][spatial_trees.nn_descent.NNDescent.from_precomputed] |
| One-shot graph | Compute approximate non-self $k$-NN graph directly | [nn_descent][spatial_trees.nn_descent.nn_descent] |
| Out-of-sample query | Greedy beam search over the diversified search graph | [NNDescent.query_knn][spatial_trees.nn_descent.NNDescent.query_knn] |
| Inspect graphs | Retrieve `(n, k)` neighbor graph or CSR diversified search graph | [neighbor_graph][spatial_trees.nn_descent.NNDescent.neighbor_graph] / [search_graph][spatial_trees.nn_descent.NNDescent.search_graph] |

[^1]: Dong, W., Moses, C., & Li, K. (2011). *Efficient $k$-nearest neighbor graph construction for generic similarity measures*. ACM WWW, 577–586.
[^2]: Dasgupta, S., & Freund, Y. (2008). *Random projection trees and low dimensional manifolds*. ACM STOC, 537–546.
[^3]: Harwood, B., & Drummond, T. (2016). *FANNG: Fast approximate nearest neighbours in high dimensional spaces*. IEEE CVPR, 5713–5722.
