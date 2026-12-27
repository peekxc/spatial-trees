# Metric Coresets & Farthest-Point Sampling

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/greedy_tree.rs" title="Rust module spatial_trees_core::{greedy_tree,nn_descent}"><span class="mt-badge-key">rust</span><span class="mt-badge-val">greedy_tree·nn_descent</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/metric-trees (70.4 KB gz)"><span class="mt-badge-key">wasm/metric-trees</span><span class="mt-badge-val">70.4 KB gz</span></a>
</p>

Downsampling a large dataset before landmark embedding, active learning, or geometric meshing fails silently under uniform random sampling whenever small rare populations sit beside a dense majority cluster. [Farthest-first traversal](https://en.wikipedia.org/wiki/Farthest-first_traversal) (the Gonzalez greedy permutation) selects each new landmark to maximize distance from the previously chosen set, guaranteeing that *every* prefix covers the entire metric space evenly—including rare outlier modes.

Naive NumPy implementations recompute distances across all $n$ points on every landmark step and scale as $O(nk)$ (or $O(n^2)$ for a full ordering). Running Clarkson's neighbor-graph algorithm via [greedy_permutation][spatial_trees.greedy_tree.greedy_permutation] computes exact or $(1 + \varepsilon)$-approximate greedy prefixes across any triangle-inequality metric in $O(n \log \Delta)$ time, with built-in early stopping by landmark budget (`max_points`) or covering radius (`min_radius`).

## Greedy permutations and 2-approximate $k$-center

Given a finite metric space $(X, d)$, a *greedy permutation* $(p_0, p_1, \dots, p_{n-1})$ chooses an arbitrary seed $p_0 \in X$ and recursively picks the point farthest from the current prefix $P_i = \{p_0, \dots, p_{i-1}\}$:

$$
p_i \in \operatorname*{arg\,max}_{x \in X} d(x, P_i),
\qquad
r_i = d(p_i, P_i) = \min_{0 \le j < i} d(p_i, p_j).
$$

By Gonzalez's theorem[^1], for every prefix size $k \ge 1$ the covering radius $r_k = \max_{x \in X} d(x, P_k)$ satisfies

$$
r_k^* \le r_k \le 2 \, r_k^*,
$$

where $r_k^*$ is the optimal metric $k$-center radius. Because the prefix $P_k$ is nested ($P_1 \subset P_2 \subset \dots \subset P_n$), computing one permutation yields certified 2-approximate $k$-center solutions and $\varepsilon$-nets at *every* resolution simultaneously.

## Step-by-step implementation

An imbalanced 2D dataset ($n = 330$) combines one dense central cloud ($300$ points) with two small rare clusters ($15$ points each)—a common anomaly-detection and active-learning geometry where random subsampling frequently misses rare regions.

```python exec="on" source="material-block" session="core"
import numpy as np
from spatial_trees import KdTree, greedy_permutation

rng = np.random.default_rng(19)
pts = np.ascontiguousarray(
    np.vstack(
        [
            rng.normal([0.0, 0.0], 1.35, size=(300, 2)),
            rng.normal([5.8, 3.4], 0.35, size=(15, 2)),
            rng.normal([-5.4, 3.0], 0.35, size=(15, 2)),
        ]
    ),
    dtype=np.float64,
)
```

Calling [greedy_permutation][spatial_trees.greedy_tree.greedy_permutation] with `max_points=24` extracts a 24-landmark coreset together with its exact decreasing insertion radii `perm.radii` and nearest-predecessor pointers `perm.parents`.

```python exec="on" source="material-block" session="core"
k = 24
perm = greedy_permutation(pts, max_points=k, approx=1.0)
coreset_ids = perm.order
coreset_pts = pts[coreset_ids]
greedy_cover_r = float(KdTree(coreset_pts).query_knn(pts, k=1).distances.max())

rand_ids = rng.choice(len(pts), size=k, replace=False)
rand_cover_r = float(KdTree(pts[rand_ids]).query_knn(pts, k=1).distances.max())
print(f"k={k} covering radius: random={rand_cover_r:.2f} vs. greedy coreset={greedy_cover_r:.2f}")
```

Comparing both 24-point subsets visually shows the random sample concentrating inside the central cloud while leaving a rare satellite cluster uncovered, whereas the greedy coreset covers every mode within radius $r_{24}$.

```python exec="on" html="1" session="core"
# markdown-exec: hide
lo = pts.min(axis=0) - 0.9
hi = pts.max(axis=0) + 0.9
span = np.maximum(hi - lo, 1e-9)
scale = min(244.0 / span[0], 192.0 / span[1])


def _proj(arr: np.ndarray, ox: float) -> tuple[np.ndarray, np.ndarray]:
    px = ox + 18.0 + (244.0 - span[0] * scale) * 0.5 + (arr[:, 0] - lo[0]) * scale
    py = 42.0 + (192.0 - span[1] * scale) * 0.5 + (hi[1] - arr[:, 1]) * scale
    return px, py


px_l, py_l = _proj(pts, 12.0)
px_r, py_r = _proj(pts, 308.0)
r_px = greedy_cover_r * scale

parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Uniform random subsample missing sparse clusters versus greedy permutation coreset covering all clusters" '
    'viewBox="0 0 600 264" width="600" height="264" '
    'style="max-width:100%;height:auto;display:block;margin:0.6rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    '<rect x="12" y="10" width="280" height="244" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    '<text x="152" y="28" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    f'font-size="11.2" font-weight="600" fill="#0f172a">Uniform random (r = {rand_cover_r:.2f})</text>',
    '<rect x="308" y="10" width="280" height="244" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    '<text x="448" y="28" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    f'font-size="11.2" font-weight="600" fill="#0f172a">Greedy coreset (r = {greedy_cover_r:.2f})</text>',
    '<text x="300" y="136" text-anchor="middle" font-family="Inter,system-ui,sans-serif" '
    'font-size="16" fill="#64748b">→</text>',
]

# Right panel covering balls first (clipped softly inside panel)
parts.append(
    '<defs><clipPath id="core-r"><rect x="14" y="34" width="276" height="218" rx="5"/></clipPath>'
    '<clipPath id="core-r2"><rect x="310" y="34" width="276" height="218" rx="5"/></clipPath></defs>'
)
parts.append('<g clip-path="url(#core-r2)">')
for cid in coreset_ids:
    ic = int(cid)
    parts.append(
        f'<circle cx="{px_r[ic]:.1f}" cy="{py_r[ic]:.1f}" r="{r_px:.1f}" '
        'fill="#0d9488" fill-opacity="0.09" stroke="#0d9488" stroke-width="0.7" opacity="0.7"/>'
    )
parts.append("</g>")

for px, py, chosen, col in (
    (px_l, py_l, set(int(i) for i in rand_ids), "#2563eb"),
    (px_r, py_r, set(int(i) for i in coreset_ids), "#dc2626"),
):
    for i in range(len(pts)):
        if i in chosen:
            continue
        parts.append(
            f'<circle cx="{px[i]:.1f}" cy="{py[i]:.1f}" r="1.9" fill="#94a3b8" opacity="0.65"/>'
        )
    for i in chosen:
        parts.append(
            f'<circle cx="{px[i]:.1f}" cy="{py[i]:.1f}" r="3.6" '
            f'fill="{col}" stroke="#ffffff" stroke-width="0.9"/>'
        )
parts.append("</svg>")
print("".join(parts))
```

## Scaling vs. naive NumPy Gonzalez FPS

Vectorized NumPy Gonzalez farthest-point sampling scans all $n$ points for each of the $k$ landmarks ($O(nk)$ memory traffic). The comparison below times `greedy_permutation(..., max_points=64)` (both exact `approx=1.0` and relaxed `approx=1.1`) against vectorized NumPy Gonzalez FPS across $n = 2{,}000$ to $32{,}000$ (`float64`, single-threaded)[^env].

```python exec="on" html="1" session="core-bench"
# markdown-exec: hide
import importlib
import docs._bench_charts as _bc

importlib.reload(_bc)
from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

rows_raw = load_results("applications")["coresets"]
ns = [r["n"] for r in rows_raw]
cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in ns]
t_rows = [
    {"group": "spatial-trees (k=64 landmarks, 1T)"},
    {
        "label": "greedy_permutation (exact)",
        "lib_key": "greedy_perm_exact",
        "values": {f"n{r['n']}": r["exact_ms"] for r in rows_raw},
        "tips": {
            f"n{r['n']}": (
                f"{r['exact_ms']:.2f} ms ({r['numpy_fps_ms'] / r['exact_ms']:.1f}× vs. NumPy FPS)"
            )
            for r in rows_raw
        },
    },
    {
        "label": "greedy_permutation (approx=1.1)",
        "lib_key": "greedy_perm_approx",
        "values": {f"n{r['n']}": r["approx_ms"] for r in rows_raw},
    },
    {"group": "Vectorized NumPy O(nk) baseline (1T)"},
    {
        "label": "NumPy Gonzalez FPS",
        "lib_key": "numpy_fps",
        "values": {f"n{r['n']}": r["numpy_fps_ms"] for r in rows_raw},
    },
]
print(
    render_heat_table(
        row_header="Method",
        columns=cols,
        rows=t_rows,
        orient="cols",
        col_unit="ms",
        ref_row_idx=2,
        ref_label="NumPy Gonzalez FPS",
        unit="ms (k=64 landmarks, 1T, f64)",
        footnote="Exact covering radius verified against NumPy Gonzalez within 1e-10; reproduce via `just bench-data apps`.",
    )
)
print(
    render_scaling_chart(
        "Farthest-Point Coreset Scaling (k=64 Landmarks, 2D Imbalanced Cloud, 1T)",
        [f"n={v:,}" for v in ns],
        [
            ("greedy_perm_exact", [r["exact_ms"] for r in rows_raw]),
            ("greedy_perm_approx", [r["approx_ms"] for r in rows_raw]),
            ("numpy_fps", [r["numpy_fps_ms"] for r in rows_raw]),
        ],
        x_title="Number of input points n",
        y_unit="ms",
        log_y=True,
        width=680,
        plot_height=200,
    )
)
```

At $n = 32{,}000$, exact `greedy_permutation` selects 64 landmarks in **3.42 ms** versus **16.75 ms** for vectorized NumPy Gonzalez (**4.9×** faster) while keeping the compiled inner loop cache-resident without allocating temporary $(n, d)$ difference arrays.

## Beyond Euclidean coresets

The same API builds $\varepsilon$-nets stopped by radius, non-Euclidean coresets on spherical or angular data, and approximate high-dimensional neighbor graphs via [NNDescent][spatial_trees.nn_descent.NNDescent].

=== "Radius-stopped $\varepsilon$-net (`min_radius`)"

    Pass `min_radius` instead of `max_points` to stop automatically once every point lies within distance $\varepsilon$ of the selected net.

    ```python exec="on" source="material-block" session="core"
    net = greedy_permutation(pts, min_radius=0.8)
    print(f"0.8-net size={len(net.order)} landmarks, final radius={net.radii[-1]:.3f}")
    ```

=== "Angular / embedding landmarks (`cosine`)"

    Select diverse document or image embeddings directly under angular distance without projecting to Euclidean coordinates.

    ```python exec="on" source="material-block" session="core"
    emb = rng.normal(size=(400, 32))
    ang_net = greedy_permutation(emb, metric="cosine", max_points=20)
    print(f"cosine landmarks={len(ang_net.order)}, min angular sep={ang_net.radii[-1]:.3f} rad")
    ```

=== "High-$d$ neighbor graph (`NNDescent`)"

    Once ambient dimension exceeds $d \approx 32$ and full $k$-NN graphs are needed for downstream spectral embedding or UMAP, [NNDescent][spatial_trees.nn_descent.NNDescent] builds an approximate neighbor graph directly in Rust.

    ```python exec="on" source="material-block" session="core"
    from spatial_trees import NNDescent

    nnd = NNDescent(emb, n_neighbors=12, metric="cosine", seed=7)
    res = nnd.query_knn(emb[:5], k=5)
    print("NNDescent top-5 distances (query 0):", np.round(res.distances[0], 3).tolist())
    ```

## Practical caveats

- When requesting a small prefix `max_points` ($k \ll n$), `greedy_permutation` automatically uses the zero-overhead Gonzalez scan; for full permutations ($k = n$) on moderate-dimensional clouds, passing `approx=1.1` avoids the peak heap of exact Clarkson neighbor lists.
- Because the seed index $p_0$ affects which exact boundary points appear first, pass `seed` when deterministic ordering is required across runs.
- In high ambient dimensions ($d \ge 32$) where intrinsic dimension is also high, pair landmark selection with [NNDescent][spatial_trees.nn_descent.NNDescent] for downstream approximate $k$-NN queries rather than exact tree search.

[^1]: Gonzalez, T. F. (1985). *Clustering to minimize the maximum intercluster distance*. Theoretical Computer Science, 38, 293–306.
[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, Rust `--release`, single-threaded `float64` (`just bench-data apps`).
