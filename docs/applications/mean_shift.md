# Mean-Shift Mode Seeking & Clustering

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/blob/main/crates/spatial_trees-core/src/dual_tree/fmm.rs" title="Rust module spatial_trees_core::dual_tree::fmm"><span class="mt-badge-key">rust</span><span class="mt-badge-val">fmm·kdtree</span></a>
  <a class="mt-badge mt-badge-wasm" href="../playground/" title="WebAssembly wasm/kernels (42.5 KB gz)"><span class="mt-badge-key">wasm/kernels</span><span class="mt-badge-val">42.5 KB gz</span></a>
</p>

What *is* a cluster? In parametric clustering—such as $k$-means or Gaussian mixtures—you choose the number of groups $k$ in advance and partition space into convex cells around $k$ centers. As Larry Wasserman emphasizes in his classic essay *"The Amazing Mean-Shift Algorithm"*[^1], nonparametric statistics offers a far more natural answer: treat the data as samples from an unknown probability density $p(x)$, define **clusters as the basins of attraction of the local maxima (modes) of $p$**, and let the geometry of the density decide both how many clusters exist and what shapes they take.

[Mean-shift](https://en.wikipedia.org/wiki/Mean_shift)[^2][^3] turns that population definition into a remarkably simple, tuning-free algorithm. You never pick $k$, you never pick a learning rate, and non-convex shapes such as crescents or rings emerge naturally from the topography of the density itself.

## Modes, gradient flow, and integral curves

Suppose $p : \mathbb{R}^d \to [0, \infty)$ is a smooth density with isolated local maxima (modes) $m_1, \dots, m_K$. Starting from any point $x \in \mathbb{R}^d$, imagine releasing a drop of water that flows *uphill* along the steepest ascent of $p$. Its trajectory is the **integral curve** $\gamma_x : [0, \infty) \to \mathbb{R}^d$ solving the gradient-flow differential equation

$$
\gamma_x(0) = x, \qquad \gamma_x'(t) = \nabla p\bigl(\gamma_x(t)\bigr).
$$

As $t \to \infty$, almost every integral curve converges to a mode $m_j = \lim_{t \to \infty} \gamma_x(t)$ where $\nabla p(m_j) = 0$. The **basin of attraction** of mode $m_j$ is the set of all starting points whose integral curves climb to the same peak:

$$
\mathcal{A}(m_j) = \Bigl\{\, x \in \mathbb{R}^d : \lim_{t \to \infty} \gamma_x(t) = m_j \,\Bigr\}.
$$

These basins partition $\mathbb{R}^d$ (up to lower-dimensional ridge boundaries separating valleys) into clusters that can curve, bend, or wrap around one another—something Voronoi partitions like $k$-means cannot express.

## Interactive integral-curve flow

Everything below runs **live in WebAssembly** (`wasm/kernels`). Adjust the **bandwidth $h$** to recompute the full FMM gradient flow on the fly, scrub the flow-time slider $t$—or press **Play**—to watch every point climb its integral curve $\gamma_i(t)$ up $\hat{p}_h$, switch to **Non-Convex Moons**, toggle **Gradient $\nabla \hat{p}$**, or hover any point to isolate its individual trajectory.

<div data-app-widget="mean-shift"></div>

## Why the mean-shift update needs no step size

In practice $p$ is unknown, so we replace it with a smooth [kernel density estimate](kde.md) built from the sample $X = \{x_1, \dots, x_n\}$ using a radially symmetric kernel $K(u) = c_K\, k(\lVert u \rVert_2^2)$ with bandwidth $h > 0$:

$$
\hat{p}_h(x) = \frac{c_K}{n h^d} \sum_{j=1}^{n} k\!\left(\frac{\lVert x - x_j \rVert_2^2}{h^2}\right).
$$

Differentiating with respect to $x$ and letting $g(s) = -k'(s) \ge 0$ be the shadow profile (for the Gaussian kernel $k(s) = e^{-s/2}$, the derivative reproduces the same Gaussian, $g(s) = \tfrac{1}{2} e^{-s/2}$!) yields

$$
\nabla \hat{p}_h(x)
= \frac{2 c_K}{n h^{d+2}} \sum_{j=1}^{n} g\!\left(\frac{\lVert x - x_j \rVert_2^2}{h^2}\right) (x_j - x)
= \frac{2 c_K}{n h^{d+2}} \left[\sum_{j=1}^{n} w_j(x)\right]
\underbrace{\left(\frac{\sum_{j=1}^{n} w_j(x)\, x_j}{\sum_{j=1}^{n} w_j(x)} - x\right)}_{m_h(x) \;\text{(the mean-shift vector)}},
$$

where $w_j(x) = g(\lVert x - x_j \rVert_2^2 / h^2)$. That identity is the magic behind the algorithm[^1][^3]: the **mean-shift vector** $m_h(x)$ always points in the exact direction of the density gradient $\nabla \hat{p}_h(x)$, scaled automatically by $1 / \hat{p}_h(x)$. In flat, low-density tails the step is large; near a sharp peak the step shrinks gently to zero without overshooting. Setting $\nabla \hat{p}_h(x) = 0$ immediately produces the fixed-point update

$$
x^{(r+1)} = \frac{\sum_{j=1}^{n} w_j\!\bigl(x^{(r)}\bigr)\, x_j}{\sum_{j=1}^{n} w_j\!\bigl(x^{(r)}\bigr)}.
$$

```python exec="on" html="1" session="ms-geom"
# markdown-exec: hide
# Conceptual single-step geometry SVG: local kernel weights pulling x toward the weighted mean.
import numpy as np

rng = np.random.default_rng(7)
nbrs = np.array(
    [
        [-1.35, -0.55],
        [-0.85, 0.65],
        [-0.30, -0.80],
        [0.45, 0.90],
        [0.85, 0.35],
        [1.15, 0.75],
        [1.40, 0.15],
        [0.95, -0.35],
        [1.55, 0.65],
        [0.60, 0.20],
        [1.25, 0.50],
        [0.25, 0.55],
    ]
)
x_cur = np.array([0.0, 0.0])
h = 1.15
w = np.exp(-0.5 * np.sum((nbrs - x_cur) ** 2, axis=1) / (h * h))
x_nxt = (w[:, None] * nbrs).sum(axis=0) / w.sum()

ox, oy, sc = 220.0, 118.0, 82.0


def _p(pt: np.ndarray) -> tuple[float, float]:
    return ox + float(pt[0]) * sc, oy - float(pt[1]) * sc


cx, cy = _p(x_cur)
nx, ny = _p(x_nxt)

svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Geometry of a single mean-shift step pulling x toward the kernel-weighted centroid" '
    'viewBox="0 0 640 220" width="640" height="220" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    "<defs>"
    '<marker id="ms-step-arr" viewBox="0 0 10 10" refX="8" refY="5" '
    'markerWidth="6" markerHeight="6" orient="auto">'
    '<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#dc2626"/>'
    "</marker>"
    "</defs>",
    '<rect x="10" y="10" width="620" height="200" rx="7" fill="#f8fafc" stroke="#e2e8f0"/>',
    # Concentric Gaussian kernel contours around x_cur
    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{h * 1.45 * sc:.1f}" fill="#fee2e2" opacity="0.22" '
    'stroke="#fca5a5" stroke-width="1.0" stroke-dasharray="4 3"/>',
    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{h * 0.9 * sc:.1f}" fill="#fecaca" opacity="0.28" '
    'stroke="#f87171" stroke-width="1.1"/>',
]

# Weighted neighbor dots sized by w_j
for pt, wj in zip(nbrs, w, strict=True):
    px, py = _p(pt)
    rad = 2.6 + 4.4 * float(wj)
    svg.append(
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
        f'stroke="#94a3b8" stroke-width="{0.5 + 1.1 * wj:.2f}" opacity="{0.2 + 0.35 * wj:.2f}"/>'
    )
    svg.append(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad:.1f}" fill="#334155" '
        f'opacity="{0.35 + 0.6 * wj:.2f}" stroke="#ffffff" stroke-width="0.8"/>'
    )

# Mean-shift arrow x_cur -> x_nxt
svg.append(
    f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{nx - 4:.1f}" y2="{ny + 1.5:.1f}" '
    'stroke="#dc2626" stroke-width="2.6" marker-end="url(#ms-step-arr)"/>'
)
svg.append(
    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.0" fill="#2563eb" stroke="#ffffff" stroke-width="1.4"/>'
)
svg.append(
    f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="5.0" fill="#dc2626" stroke="#ffffff" stroke-width="1.4"/>'
)
svg.append(
    f'<text x="{cx - 18:.1f}" y="{cy + 18:.1f}" font-family="Inter,system-ui,sans-serif" '
    'font-size="10.5" font-weight="700" fill="#2563eb">x⁽ʳ⁾</text>'
)
svg.append(
    f'<text x="{nx + 8:.1f}" y="{ny - 6:.1f}" font-family="Inter,system-ui,sans-serif" '
    'font-size="10.5" font-weight="700" fill="#dc2626">x⁽ʳ⁺¹⁾ (weighted centroid)</text>'
)
svg.append(
    f'<text x="{(cx + nx) * 0.5 + 4:.1f}" y="{(cy + ny) * 0.5 + 17:.1f}" '
    'font-family="Inter,system-ui,sans-serif" font-size="9.5" font-weight="600" '
    'fill="#dc2626">m(x) ∝ ∇p̂(x) / p̂(x)</text>'
)

# Explanatory callout box on the right
svg.extend(
    [
        '<rect x="424" y="28" width="192" height="164" rx="6" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="438" y="48" font-family="Inter,system-ui,sans-serif" font-size="10.8" '
        'font-weight="700" fill="#0f172a">One Mean-Shift Step</text>',
        '<text x="438" y="68" font-family="Inter,system-ui,sans-serif" font-size="9.3" '
        'fill="#334155">1. Center kernel Kₕ at x⁽ʳ⁾.</text>',
        '<text x="438" y="88" font-family="Inter,system-ui,sans-serif" font-size="9.3" '
        'fill="#334155">2. Weight nearby points by</text>',
        '<text x="448" y="102" font-family="JetBrains Mono,monospace" font-size="8.8" '
        'fill="#475569">wⱼ = Kₕ(x⁽ʳ⁾, xⱼ).</text>',
        '<text x="438" y="124" font-family="Inter,system-ui,sans-serif" font-size="9.3" '
        'fill="#334155">3. Jump directly to the</text>',
        '<text x="448" y="138" font-family="Inter,system-ui,sans-serif" font-size="9.3" '
        'fill="#334155">weighted mean x⁽ʳ⁺¹⁾.</text>',
        '<text x="438" y="160" font-family="Inter,system-ui,sans-serif" font-size="9.3" '
        'fill="#334155">4. Repeat until ‖m(x)‖ &lt; ε,</text>',
        '<text x="448" y="174" font-family="Inter,system-ui,sans-serif" font-size="9.3" '
        'fill="#334155">then merge nearby modes.</text>',
    ]
)
svg.append("</svg>")
print("".join(svg))
```

## Asymptotic mode and boundary convergence

How faithfully do empirical mean-shift clusters recover the population gradient-flow basins as $n \to \infty$? Arias-Castro, Mason, and Pelletier[^4] proved that when the bandwidth $h = h(n) \to 0$ slowly enough that

$$
\frac{n\, h(n)^{d+2}}{\log n} \;\longrightarrow\; \infty
$$

(for example the plug-in scaling $h(n) \propto n^{-1/(d+4)}$), both $\hat{p}_h$ and its gradient $\nabla \hat{p}_h$ converge uniformly to $p$ and $\nabla p$:

- The estimated modes $\hat{m}_j$ converge to the exact population modes $\mu_j$ (hollow rings below), while spurious small-sample peaks flatten out.
- The empirical basins of attraction $\hat{\mathcal{A}}(\hat{m}_j)$ converge to the true population basins separated by the dashed **valley boundary** $y = x$ passing through the saddle point $x^* = (0, 0)$[^morse_ms].

Press **Play** or scrub $n \in [24, 1{,}024]$ (step $16$, evaluated **live in WebAssembly** via `wasm/kernels`) to watch modes and cluster boundaries converge in real time.

<div data-app-widget="ms-convergence"></div>

## Using `spatial_trees.meanshift`

All fixed-point acceleration—positive coordinate shifting, dual-tree Taylor FMM (`dual_kernel_sum`), single-tree Barnes–Hut (`QuadTree.barnes_hut`), arbitrary-dimension compact-kernel ball averages (`KdTree.radius_means`), active-point freezing, blurring updates, grid-bin seeding, and ball-peeling mode merging—is encapsulated in [mean_shift][spatial_trees.meanshift.mean_shift].

```python exec="on" source="material-block" session="ms-code"
import numpy as np
from spatial_trees import data, mean_shift

pts = data.gaussian_modes(400, std=0.75, seed=11)

# Smooth Gaussian mean-shift (dual-tree FMM in 2D)
res = mean_shift(pts, bandwidth=1.0, kernel="gaussian", return_history=True)
print(
    f"converged in {res.n_iter} steps -> {res.n_modes} modes, "
    f"sizes={np.bincount(res.labels).tolist()}"
)
```

At its core, one smooth mean-shift step is simply three weighted kernel sums against the fixed reference cloud:

```python
# Core algorithmic step (encapsulated inside `mean_shift`)
den = dual_kernel_sum(qt_cur, qt_ref, kernel=Gaussian(h)).values
x_next = np.column_stack(
    [
        dual_kernel_sum(qt_cur, qt_ref, kernel=Gaussian(h), weights=ref[:, 0]).values / den,
        dual_kernel_sum(qt_cur, qt_ref, kernel=Gaussian(h), weights=ref[:, 1]).values / den,
    ]
)
```

## Grid-seeded (binned) mean-shift

Tracing an integral curve from every sample point $x_i \in X$ recovers exact basins of attraction, yet when $n$ is large and you only need mode locations and cluster labels, many neighboring points follow nearly identical trajectories. **Grid-seeded (binned) mean-shift**[^3] quantizes the input onto an axis-aligned cubic lattice of cell width $h$ and runs fixed-point ascent only from the centers of cells containing at least $m_{\min}$ points:

$$
C_g = \prod_{j=1}^{d} \bigl[g_j h,\; (g_j + 1) h\bigr), \qquad
\mathcal{G}_h(X) = \Bigl\{\, \bigl(g + \tfrac{1}{2}\bigr) h : g \in \mathbb{Z}^d,\; \lvert X \cap C_g \rvert \ge m_{\min} \,\Bigr\}.
$$

Because the number of occupied cells $m = \lvert \mathcal{G}_h(X) \rvert$ depends on the support volume of $X$ rather than sample size $n$, the solver shifts only $m \ll n$ trajectories against the full reference cloud (via single-tree `QuadTree.barnes_hut` for smooth planar kernels or `KdTree.radius_means` for compact kernels), merges the converged endpoints into unique modes $\hat{m}_1, \dots, \hat{m}_K$, and assigns every observation $x_i \in X$ to its nearest mode via 1-NN search ([KdTree.query_knn][spatial_trees.kdtree.KdTree.query_knn]).

The diagram below shows both stages on the four-mode planar cloud: occupied lattice cells with $\lvert X \cap C_g \rvert \ge 2$ spawn $m \ll n$ seed trajectories climbing to the four modes (left), after which every sample point inherits the label of its nearest mode (right).

```python exec="on" html="1" session="ms-bin-svg"
# markdown-exec: hide
import numpy as np
from spatial_trees import data, mean_shift

pts_b = data.gaussian_modes(320, std=0.72, seed=11)
h_bin = 1.25
min_freq = 2
res_b = mean_shift(
    pts_b,
    bandwidth=h_bin,
    kernel="gaussian",
    bin_seeding=True,
    min_bin_freq=min_freq,
    return_history=True,
)
raw_bins, bin_counts = np.unique(
    np.floor(pts_b / h_bin).astype(np.int64), axis=0, return_counts=True
)
kept_bins = raw_bins[bin_counts >= min_freq]
drop_bins = raw_bins[bin_counts < min_freq]

palette = ("#2563eb", "#dc2626", "#0d9488", "#ea580c", "#7c3aed")
xmin, xmax = -5.6, 5.6
ymin, ymax = -4.6, 5.4


def _map(pt: np.ndarray, x0: float, y0: float, pw: float, ph: float) -> tuple[float, float]:
    sx = x0 + (float(pt[0]) - xmin) / (xmax - xmin) * pw
    sy = y0 + (ymax - float(pt[1])) / (ymax - ymin) * ph
    return sx, sy


W, H = 680, 275
pw, ph = 296.0, 210.0
lx0, rx0, py0 = 24.0, 360.0, 44.0

parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Grid-seeded mean-shift: quantized lattice seeds and 1-NN mode assignment" '
    f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    "<defs>"
    f'<clipPath id="ms-bin-l"><rect x="{lx0}" y="{py0}" width="{pw}" height="{ph}" rx="5"/></clipPath>'
    f'<clipPath id="ms-bin-r"><rect x="{rx0}" y="{py0}" width="{pw}" height="{ph}" rx="5"/></clipPath>'
    "</defs>",
    f'<text x="{lx0}" y="22" font-family="Inter,system-ui,sans-serif" font-size="11.5" '
    f'font-weight="700" fill="#0f172a">1. Lattice seeds (m = {len(kept_bins)} of n = {len(pts_b)}, '
    f"m_min = {min_freq})</text>",
    f'<text x="{lx0}" y="35" font-family="Inter,system-ui,sans-serif" font-size="9.2" '
    'fill="#64748b">Shaded cells launch trajectories; dashed cells (&lt; 2 pts) are skipped</text>',
    f'<text x="{rx0}" y="22" font-family="Inter,system-ui,sans-serif" font-size="11.5" '
    f'font-weight="700" fill="#0f172a">2. Nearest-mode assignment ({res_b.n_modes} modes)</text>',
    f'<text x="{rx0}" y="35" font-family="Inter,system-ui,sans-serif" font-size="9.2" '
    'fill="#64748b">All n points assigned to nearest converged mode via 1-NN</text>',
    f'<rect x="{lx0}" y="{py0}" width="{pw}" height="{ph}" rx="5" fill="#f8fafc" stroke="#cbd5e1"/>',
    f'<rect x="{rx0}" y="{py0}" width="{pw}" height="{ph}" rx="5" fill="#f8fafc" stroke="#cbd5e1"/>',
    '<g clip-path="url(#ms-bin-l)">',
]

# Lattice grid lines on left panel
gx_start = int(np.floor(xmin / h_bin))
gx_end = int(np.ceil(xmax / h_bin))
gy_start = int(np.floor(ymin / h_bin))
gy_end = int(np.ceil(ymax / h_bin))
for gx in range(gx_start, gx_end + 1):
    x_px, _ = _map(np.array([gx * h_bin, 0.0]), lx0, py0, pw, ph)
    parts.append(
        f'<line x1="{x_px:.1f}" y1="{py0}" x2="{x_px:.1f}" y2="{py0 + ph}" '
        'stroke="#e2e8f0" stroke-width="0.8"/>'
    )
for gy in range(gy_start, gy_end + 1):
    _, y_px = _map(np.array([0.0, gy * h_bin]), lx0, py0, pw, ph)
    parts.append(
        f'<line x1="{lx0}" y1="{y_px:.1f}" x2="{lx0 + pw}" y2="{y_px:.1f}" '
        'stroke="#e2e8f0" stroke-width="0.8"/>'
    )

# Cell highlights (filtered vs kept)
cell_w = h_bin / (xmax - xmin) * pw
cell_h = h_bin / (ymax - ymin) * ph
for gx, gy in drop_bins:
    x_px, y_top = _map(np.array([gx * h_bin, (gy + 1) * h_bin]), lx0, py0, pw, ph)
    parts.append(
        f'<rect x="{x_px:.1f}" y="{y_top:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" '
        'fill="none" stroke="#94a3b8" stroke-width="0.8" stroke-dasharray="2 2"/>'
    )
for gx, gy in kept_bins:
    x_px, y_top = _map(np.array([gx * h_bin, (gy + 1) * h_bin]), lx0, py0, pw, ph)
    parts.append(
        f'<rect x="{x_px:.1f}" y="{y_top:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" '
        'fill="#dbeafe" fill-opacity="0.45" stroke="#93c5fd" stroke-width="0.8"/>'
    )

# Background sample points on left panel
for pt in pts_b:
    px, py = _map(pt, lx0, py0, pw, ph)
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.8" fill="#64748b" opacity="0.45"/>')

# Seed trajectories on left panel
hist_b = res_b.history or ()
for si in range(len(kept_bins)):
    coords = " ".join(
        f"{_map(snap[si], lx0, py0, pw, ph)[0]:.1f},{_map(snap[si], lx0, py0, pw, ph)[1]:.1f}"
        for snap in hist_b
    )
    parts.append(
        f'<polyline points="{coords}" fill="none" stroke="#2563eb" stroke-width="1.15" opacity="0.72"/>'
    )
    sx, sy = _map(hist_b[0][si], lx0, py0, pw, ph)
    parts.append(
        f'<rect x="{sx - 2.3:.1f}" y="{sy - 2.3:.1f}" width="4.6" height="4.6" '
        'fill="#ffffff" stroke="#2563eb" stroke-width="1.2"/>'
    )

for mode in res_b.modes:
    mx, my = _map(mode, lx0, py0, pw, ph)
    parts.append(
        f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="5.0" fill="#dc2626" '
        'stroke="#ffffff" stroke-width="1.5"/>'
    )
parts.append("</g>")

# Right panel: 1-NN Voronoi assignment around discovered modes
parts.append('<g clip-path="url(#ms-bin-r)">')
for pt, lbl in zip(pts_b, res_b.labels, strict=True):
    px, py = _map(pt, rx0, py0, pw, ph)
    col = palette[int(lbl) % len(palette)]
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.3" fill="{col}" opacity="0.78"/>')
for idx, mode in enumerate(res_b.modes):
    mx, my = _map(mode, rx0, py0, pw, ph)
    col = palette[idx % len(palette)]
    parts.append(
        f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="5.5" fill="{col}" '
        'stroke="#0f172a" stroke-width="1.6"/>'
    )
parts.append("</g>")

# Compact legend footer
parts.extend(
    [
        '<rect x="24" y="261" width="7" height="7" fill="#ffffff" stroke="#2563eb" stroke-width="1.2"/>',
        '<text x="36" y="268" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">Seed center</text>',
        '<line x1="108" y1="264.5" x2="124" y2="264.5" stroke="#2563eb" stroke-width="1.4"/>',
        '<text x="129" y="268" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">Seed trajectory</text>',
        '<circle cx="218" cy="264.5" r="4.0" fill="#dc2626" stroke="#ffffff" stroke-width="1.1"/>',
        '<text x="227" y="268" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">Converged mode</text>',
        '<text x="360" y="268" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">'
        "Nearest-mode 1-NN assignment induces Voronoi boundaries around modes.</text>",
        "</svg>",
    ]
)
print("".join(parts))
```

Enabling `bin_seeding=True` with optional `min_bin_freq` recovers the same mode centers at a fraction of the cost; when clusters are non-convex (such as interlocking crescents whose true gradient-flow basins $\mathcal{A}(m_j)$ curve past a Euclidean midpoint), keep `bin_seeding=False` so every point traces its own integral curve.

```python exec="on" source="material-block" session="ms-code"
res_bin = mean_shift(pts, bandwidth=1.0, kernel="gaussian", bin_seeding=True, min_bin_freq=2)
print(
    f"grid-seeded: {len(res_bin.shifted)} seeds -> {res_bin.n_modes} modes "
    f"in {res_bin.n_iter} steps"
)
```

## Blurring mean-shift

Standard mean-shift holds the reference sample $X$ fixed so that every trajectory climbs the static density estimate $\hat{p}_h$. **Blurring mean-shift**[^2][^3][^5] replaces the static reference cloud with the *current* shifted cloud $X^{(r)} = \{x_1^{(r)}, \dots, x_n^{(r)}\}$ on every iteration:

$$
x_i^{(r+1)} = \frac{\sum_{j=1}^{n} w\!\left(\lVert x_i^{(r)} - x_j^{(r)} \rVert_2^2 / h^2\right)\, x_j^{(r)}}{\sum_{j=1}^{n} w\!\left(\lVert x_i^{(r)} - x_j^{(r)} \rVert_2^2 / h^2\right)}, \qquad X^{(0)} = X.
$$

Because every point pulls its neighbors closer while being pulled inward itself, each cluster contracts on itself as a coupled diffusion-sharpening process. Carreira-Perpiñán[^5] showed that Gaussian blurring mean-shift converges **cubically** locally (versus linear convergence for standard mean-shift), collapsing well-separated clusters onto tight point masses in roughly half as many iterations. That speed comes with a distinct theoretical caveat: unlike standard mean-shift, iterating an infinitely supported Gaussian blurring flow forever eventually merges every cluster into a single global centroid, so stopping on the sharp metastable plateau (`tol`, `max_iter`) is essential.

The figure below contrasts the two flows on the same four-mode planar dataset: blurring tightens the entire sample onto four pinpoint cores within five steps (left), crossing `tol = 1e-3` in less than half the iterations required by standard mean-shift (right).

```python exec="on" html="1" session="ms-blur-svg"
# markdown-exec: hide
import math
import numpy as np
from spatial_trees import data, mean_shift

pts_bl = data.gaussian_modes(320, std=0.72, seed=11)
res_std = mean_shift(pts_bl, bandwidth=1.0, kernel="gaussian", blur=False, return_history=True)
res_blr = mean_shift(pts_bl, bandwidth=1.0, kernel="gaussian", blur=True, return_history=True)

h_std = res_std.history or ()
h_blr = res_blr.history or ()
steps_std = [
    float(np.max(np.linalg.norm(h_std[i] - h_std[i - 1], axis=1))) for i in range(1, len(h_std))
]
steps_blr = [
    float(np.max(np.linalg.norm(h_blr[i] - h_blr[i - 1], axis=1))) for i in range(1, len(h_blr))
]

xmin, xmax = -5.6, 5.6
ymin, ymax = -4.6, 5.4
W, H = 680, 265
lx0, py0, pw, ph = 24.0, 44.0, 296.0, 186.0
rx0, rpw = 382.0, 274.0


def _m(pt: np.ndarray) -> tuple[float, float]:
    return (
        lx0 + (float(pt[0]) - xmin) / (xmax - xmin) * pw,
        py0 + (ymax - float(pt[1])) / (ymax - ymin) * ph,
    )


parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Blurring mean-shift cloud collapse and step-size convergence vs standard mean-shift" '
    f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'style="max-width:100%;height:auto;display:block;margin:0.65rem auto;'
    'background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
    f'<defs><clipPath id="ms-bl-l"><rect x="{lx0}" y="{py0}" width="{pw}" height="{ph}" rx="5"/></clipPath></defs>',
    f'<text x="{lx0}" y="22" font-family="Inter,system-ui,sans-serif" font-size="11.5" '
    'font-weight="700" fill="#0f172a">Cloud contraction under blurring (r = 0 → 2 → 5)</text>',
    f'<text x="{lx0}" y="35" font-family="Inter,system-ui,sans-serif" font-size="9.2" '
    'fill="#64748b">Reference points move inward together onto pinpoint cores</text>',
    f'<text x="{rx0 - 18}" y="22" font-family="Inter,system-ui,sans-serif" font-size="11.5" '
    'font-weight="700" fill="#0f172a">Max step norm vs. iteration</text>',
    f'<text x="{rx0 - 18}" y="35" font-family="Inter,system-ui,sans-serif" font-size="9.2" '
    f'fill="#64748b">Blurring: {res_blr.n_iter} steps vs. Standard: {res_std.n_iter} steps (tol = 1e-3)</text>',
    f'<rect x="{lx0}" y="{py0}" width="{pw}" height="{ph}" rx="5" fill="#f8fafc" stroke="#cbd5e1"/>',
    '<g clip-path="url(#ms-bl-l)">',
]

snap_mid = h_blr[min(2, len(h_blr) - 1)]
snap_end = h_blr[-1]
# Motion trails for a readable subset of points
for i in range(0, len(pts_bl), 3):
    x0p, y0p = _m(h_blr[0][i])
    xmp, ymp = _m(snap_mid[i])
    xep, yep = _m(snap_end[i])
    parts.append(
        f'<polyline points="{x0p:.1f},{y0p:.1f} {xmp:.1f},{ymp:.1f} {xep:.1f},{yep:.1f}" '
        'fill="none" stroke="#cbd5e1" stroke-width="0.9" opacity="0.75"/>'
    )
for pt in h_blr[0]:
    px, py = _m(pt)
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.8" fill="#94a3b8" opacity="0.55"/>')
for pt in snap_mid:
    px, py = _m(pt)
    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.0" fill="#f59e0b" opacity="0.72"/>')
for mode in res_blr.modes:
    mx, my = _m(mode)
    parts.append(
        f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="5.2" fill="#7c3aed" '
        'stroke="#ffffff" stroke-width="1.5"/>'
    )
parts.append("</g>")

# Right panel: log-Y convergence curve
max_it = max(len(steps_std), len(steps_blr))
log_lo, log_hi = -4.2, 0.6


def _cx(it_idx: int) -> float:
    return rx0 + (it_idx - 1) / max(max_it - 1, 1) * rpw


def _cy(val: float) -> float:
    lv = max(log_lo, min(log_hi, math.log10(max(val, 1e-6))))
    return py0 + (log_hi - lv) / (log_hi - log_lo) * ph


for exp in (-4, -3, -2, -1, 0):
    yy = _cy(10.0**exp)
    parts.append(
        f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rpw}" y2="{yy:.1f}" '
        'stroke="#f1f5f9" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{rx0 - 6}" y="{yy + 3.2:.1f}" text-anchor="end" '
        f'font-family="ui-monospace,monospace" font-size="8.8" fill="#64748b">10^{exp}</text>'
    )

# Tolerance reference line at 1e-3
y_tol = _cy(1e-3)
parts.append(
    f'<line x1="{rx0}" y1="{y_tol:.1f}" x2="{rx0 + rpw}" y2="{y_tol:.1f}" '
    'stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4 3"/>'
)
parts.append(
    f'<text x="{rx0 + rpw - 2:.1f}" y="{y_tol - 4:.1f}" text-anchor="end" '
    'font-family="Inter,system-ui,sans-serif" font-size="8.5" fill="#64748b">tol = 10⁻³</text>'
)

# Axes
parts.append(
    f'<line x1="{rx0}" y1="{py0}" x2="{rx0}" y2="{py0 + ph}" stroke="#cbd5e1" stroke-width="1.1"/>'
)
parts.append(
    f'<line x1="{rx0}" y1="{py0 + ph}" x2="{rx0 + rpw}" y2="{py0 + ph}" '
    'stroke="#cbd5e1" stroke-width="1.1"/>'
)
for tick in range(1, max_it + 1, 2):
    xx = _cx(tick)
    parts.append(
        f'<text x="{xx:.1f}" y="{py0 + ph + 14:.1f}" text-anchor="middle" '
        f'font-family="ui-monospace,monospace" font-size="9" fill="#475569">{tick}</text>'
    )
parts.append(
    f'<text x="{rx0 + rpw / 2:.1f}" y="{py0 + ph + 28:.1f}" text-anchor="middle" '
    'font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#64748b">Iteration r</text>'
)

for series, col, dash in ((steps_std, "#dc2626", ""), (steps_blr, "#7c3aed", "")):
    pts_str = " ".join(f"{_cx(i + 1):.1f},{_cy(v):.1f}" for i, v in enumerate(series))
    parts.append(f'<polyline points="{pts_str}" fill="none" stroke="{col}" stroke-width="2.1"/>')
    for i, v in enumerate(series):
        parts.append(
            f'<circle cx="{_cx(i + 1):.1f}" cy="{_cy(v):.1f}" r="3.0" '
            f'fill="{col}" stroke="#ffffff" stroke-width="0.9"/>'
        )

# Legends
parts.extend(
    [
        '<circle cx="30" cy="249" r="3.2" fill="#94a3b8"/>',
        '<text x="38" y="252" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">r = 0</text>',
        '<circle cx="80" cy="249" r="3.2" fill="#f59e0b"/>',
        '<text x="88" y="252" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">r = 2</text>',
        '<circle cx="130" cy="249" r="4.0" fill="#7c3aed" stroke="#ffffff" stroke-width="1"/>',
        '<text x="139" y="252" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#475569">Converged (r = 5)</text>',
        '<line x1="382" y1="60" x2="398" y2="60" stroke="#dc2626" stroke-width="2.1"/>',
        '<text x="403" y="63" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#334155">Standard MS</text>',
        '<line x1="482" y1="60" x2="498" y2="60" stroke="#7c3aed" stroke-width="2.1"/>',
        '<text x="503" y="63" font-family="Inter,system-ui,sans-serif" font-size="9.2" fill="#334155">Blurring MS</text>',
        "</svg>",
    ]
)
print("".join(parts))
```

Pass `blur=True` to [mean_shift][spatial_trees.meanshift.mean_shift] with either smooth planar kernels or arbitrary-dimension compact kernels:

```python exec="on" source="material-block" session="ms-code"
res_blur = mean_shift(pts, bandwidth=1.0, kernel="gaussian", blur=True)
print(f"blurring: converged in {res_blur.n_iter} steps -> {res_blur.n_modes} modes")
```

## Scaling vs. `sklearn.cluster.MeanShift`

The tabs below compare full end-to-end mode discovery via [mean_shift][spatial_trees.meanshift.mean_shift] against `sklearn.cluster.MeanShift` on four-mode planar mixtures (`float64`, single-threaded)[^env], grouping **all-points & blurring flows** against `bin_seeding=False` and **grid-seeded flows** against `bin_seeding=True` so peers always solve the same problem. To match second moments in $\mathbb{R}^2$, the flat ball of radius $R = 2.0$ ($\mathrm{Var} = R^2 / 4$) is paired with a Gaussian of width $\sigma = R / 2 = 1.0$.

=== "All-points & blurring"

    ```python exec="on" html="1" session="ms-bench"
    # markdown-exec: hide
    import importlib
    import docs._bench_charts as _bc

    importlib.reload(_bc)
    from docs._bench_charts import load_results, render_heat_table, render_scaling_chart

    m_rows = load_results("applications")["mean_shift"]
    m_ns = [r["n"] for r in m_rows]
    m_cols = [{"key": f"n{v}", "label": f"n = {v:,}", "swatch": False} for v in m_ns]

    print(
        render_scaling_chart(
            "All-Points & Blurring Mean-Shift — spatial-trees vs. sklearn (bin_seeding=False, 1T)",
            [f"n={v:,}" for v in m_ns],
            [
                ("ms_blur_flat", [r["blur_flat_ms"] for r in m_rows]),
                ("ms_flat_kd", [r["flat_kd_ms"] for r in m_rows]),
                ("fmm_order1", [r["fmm_ms"] for r in m_rows]),
                ("ms_blur_gauss", [r["blur_gauss_ms"] for r in m_rows]),
                ("sklearn_ms_all", [r["sklearn_all_ms"] for r in m_rows]),
            ],
            x_title="Number of planar points n",
            y_unit="ms",
            log_y=True,
            width=680,
            plot_height=215,
        )
    )

    all_rows = [
        {"group": "spatial-trees (all-points & blurring, 1T)"},
        {
            "label": "Blurring flat-ball MS",
            "lib_key": "ms_blur_flat",
            "values": {f"n{r['n']}": r["blur_flat_ms"] for r in m_rows},
            "tips": {f"n{r['n']}": f"{r['n_iter_blur_flat']} iterations" for r in m_rows},
        },
        {
            "label": "KdTree flat-ball MS",
            "lib_key": "ms_flat_kd",
            "values": {f"n{r['n']}": r["flat_kd_ms"] for r in m_rows},
            "tips": {f"n{r['n']}": f"{r['n_iter_flat']} iterations" for r in m_rows},
        },
        {
            "label": "FMM Gaussian MS (order=1)",
            "lib_key": "fmm_order1",
            "values": {f"n{r['n']}": r["fmm_ms"] for r in m_rows},
            "tips": {f"n{r['n']}": f"{r['n_iter_fmm']} iterations" for r in m_rows},
        },
        {
            "label": "Blurring Gaussian MS (order=1)",
            "lib_key": "ms_blur_gauss",
            "values": {f"n{r['n']}": r["blur_gauss_ms"] for r in m_rows},
            "tips": {f"n{r['n']}": f"{r['n_iter_blur_gauss']} iterations" for r in m_rows},
        },
        {"group": "scikit-learn baseline (1T)"},
        {
            "label": "sklearn.MeanShift (all seeds)",
            "lib_key": "sklearn_ms_all",
            "pill": "bin=False",
            "values": {f"n{r['n']}": r["sklearn_all_ms"] for r in m_rows},
        },
    ]
    tbl_all = render_heat_table(
        row_header="Solver",
        columns=m_cols,
        rows=all_rows,
        orient="cols",
        col_unit="ms",
        ref_row_idx=4,
        ref_label="sklearn.MeanShift (bin=False)",
        unit="ms (end-to-end to convergence, 4 modes, 1T)",
        footnote="Verified 4 exact modes across all solvers; hover cells for iteration counts.",
    )
    print(f'<details class="info"><summary>Data table</summary>{tbl_all}</details>')
    ```

=== "Grid-seeded (`bin_seeding=True`)"

    ```python exec="on" html="1" session="ms-bench"
    # markdown-exec: hide
    print(
        render_scaling_chart(
            "Grid-Seeded Mean-Shift — spatial-trees vs. sklearn (bin_seeding=True, 1T)",
            [f"n={v:,}" for v in m_ns],
            [
                ("ms_bin_flat", [r["bin_flat_ms"] for r in m_rows]),
                ("ms_bin_gauss", [r["bin_gauss_ms"] for r in m_rows]),
                ("sklearn_ms_bin", [r["sklearn_bin_ms"] for r in m_rows]),
            ],
            x_title="Number of planar points n",
            y_unit="ms",
            log_y=True,
            width=680,
            plot_height=215,
        )
    )

    bin_rows = [
        {"group": "spatial-trees (grid-seeded, 1T)"},
        {
            "label": "KdTree flat-ball MS (binned)",
            "lib_key": "ms_bin_flat",
            "values": {f"n{r['n']}": r["bin_flat_ms"] for r in m_rows},
            "tips": {f"n{r['n']}": f"{r['n_seeds_flat']} grid seeds" for r in m_rows},
        },
        {
            "label": "Gaussian MS (binned, BH)",
            "lib_key": "ms_bin_gauss",
            "values": {f"n{r['n']}": r["bin_gauss_ms"] for r in m_rows},
            "tips": {f"n{r['n']}": f"{r['n_seeds_gauss']} grid seeds" for r in m_rows},
        },
        {"group": "scikit-learn baseline (1T)"},
        {
            "label": "sklearn.MeanShift (binned)",
            "lib_key": "sklearn_ms_bin",
            "pill": "bin=True",
            "values": {f"n{r['n']}": r["sklearn_bin_ms"] for r in m_rows},
        },
    ]
    tbl_bin = render_heat_table(
        row_header="Solver",
        columns=m_cols,
        rows=bin_rows,
        orient="cols",
        col_unit="ms",
        ref_row_idx=2,
        ref_label="sklearn.MeanShift (bin=True)",
        unit="ms (end-to-end to convergence, 4 modes, 1T)",
        footnote="Verified 4 exact modes across all solvers; hover cells for occupied seed counts m.",
    )
    print(f'<details class="info"><summary>Data table</summary>{tbl_bin}</details>')
    ```

In **all-points mode** at $n = 4{,}000$, zero-allocation whole-box coordinate sums ([KdTree.radius_means][spatial_trees.kdtree.KdTree.radius_means]) complete exact flat-ball mean-shift in **15.8 ms** (**187× faster** than `sklearn.MeanShift(bin_seeding=False)` at **2,947 ms**), while blurring flat-ball finishes in **9.6 ms** (**307× faster**). Smooth Gaussian FMM runs in **151.8 ms** (**19.4× faster** than `sklearn`), and blurring Gaussian outpaces standard FMM by **1.6–3.2×** up to $n = 1{,}000$ before the tightly collapsed final step increases near-field leaf density at $n = 4{,}000$ (**164.3 ms**). In **grid-seeded mode** at $n = 4{,}000$, `KdTree` flat-ball finishes in **1.89 ms** (**19.0× faster** than `sklearn.MeanShift(bin_seeding=True)` at **35.9 ms**) and smooth Gaussian Barnes–Hut finishes in **10.1 ms** (**3.6× faster**).

## Kernels and anisotropic bandwidths

Every kernel listed below works in both [mean_shift][spatial_trees.meanshift.mean_shift] (as the local weight profile $w(u)$) and [kde][spatial_trees.kde.kde] (with exact $d$-dimensional normalization for all compact kernels), where $u = \lVert x - x_j \rVert_2 / h$:

| Kernel | Weight profile $w(u)$ | Support & backend |
|---|---|---|
| `"gaussian"` | $e^{-u^2 / 2}$ | Infinite; 2D FMM / Barnes–Hut, exact in $d \ge 3$ |
| `"laplace"` | $e^{-u}$ | Infinite; 2D FMM / Barnes–Hut, exact in $d \ge 3$ |
| `"matern32"` | $(1 + \sqrt{3}\, u)\, e^{-\sqrt{3}\, u}$ | Infinite; 2D FMM / Barnes–Hut, exact in $d \ge 3$ |
| `"cauchy"` | $(1 + u^2)^{-1}$ | Infinite; 2D FMM / Barnes–Hut, exact in $d \ge 3$ |
| `"uniform"` / `"boxcar"` / `"flat"` | $\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); $O(1)$ whole-box `KdTree` in any $d$ |
| `"triangular"` | $(1 - u)\,\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); zero-alloc `KdTree` in any $d$ |
| `"epanechnikov"` | $(1 - u^2)\,\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); zero-alloc `KdTree` in any $d$ |
| `"biweight"` / `"quartic"` | $(1 - u^2)^2\,\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); zero-alloc `KdTree` in any $d$ |
| `"triweight"` | $(1 - u^2)^3\,\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); zero-alloc `KdTree` in any $d$ |
| `"tricube"` | $(1 - u^3)^3\,\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); zero-alloc `KdTree` in any $d$ |
| `"cosine"` | $\cos(\tfrac{\pi}{2} u)\,\mathbf{1}_{u \le 1}$ | Compact ($u \le 1$); zero-alloc `KdTree` in any $d$ |

=== "Compact kernels (any $d$)"

    All seven compactly supported kernels run directly inside [KdTree.radius_means][spatial_trees.kdtree.KdTree.radius_means] in arbitrary ambient dimension $d \ge 1$ without materializing neighbor graphs.

    ```python exec="on" source="material-block" session="ms-code"
    for name in ("uniform", "triangular", "epanechnikov", "biweight", "triweight", "tricube", "cosine"):
        r_k = mean_shift(pts, bandwidth=2.4, kernel=name)
        print(f"{name:13s}: {r_k.n_modes} modes in {r_k.n_iter:2d} steps")
    ```

=== "Anisotropic covariance (`scott`)"

    Passing `bandwidth="scott"`, `"silverman"`, or a custom $(d, d)$ positive-definite matrix applies Cholesky whitening automatically for Gaussian mean-shift.

    ```python exec="on" source="material-block" session="ms-code"
    res_scott = mean_shift(pts, bandwidth="scott", kernel="gaussian")
    print(f"Scott full-covariance: {res_scott.n_modes} modes in {res_scott.n_iter} steps")
    ```

=== "Heavy-tailed kernels"

    Replacing `"gaussian"` with `"laplace"`, `"matern32"`, or `"cauchy"` keeps 2D FMM / Barnes–Hut acceleration while changing how strongly distant points pull trajectories.

    ```python exec="on" source="material-block" session="ms-code"
    for name in ("laplace", "matern32", "cauchy"):
        r_h = mean_shift(pts, bandwidth=1.0, kernel=name)
        print(f"{name:10s}: {r_h.n_modes} modes in {r_h.n_iter:2d} steps")
    ```

## Practical caveats

- Bandwidth choice $h$ governs the resolution of the mode hierarchy: too small fragments each cluster into spurious sample-noise peaks, while too large merges distinct modes together. Inspecting the underlying density surface across scales in the [Kernel Density](kde.md) guide makes bandwidth selection transparent.
- Always shift coordinate weights strictly positive before calling `dual_kernel_sum` or `QuadTree.barnes_hut` directly with coordinate weights $w_x, w_y$, so opposite-sign weights inside a cell cannot cancel inside weighted cell centroids.
- Smooth infinite-support kernels (`"gaussian"`, `"laplace"`, `"matern32"`, `"cauchy"`) use fast `QuadTree` FMM / Barnes–Hut in $\mathbb{R}^2$ and fall back to exact dense sums in $d \ge 3$; for fast high-dimensional mode seeking, choose any of the seven compactly supported `KdTree` kernels above.

[^1]: Wasserman, L. (2012). *The Amazing Mean Shift Algorithm*. Normal Deviate ([blog post](https://normaldeviate.wordpress.com/2012/07/20/the-amazing-mean-shift-algorithm/)).
[^2]: Fukunaga, K., & Hostetler, L. D. (1975). *The estimation of the gradient of a density function, with applications in pattern recognition*. IEEE Transactions on Information Theory, 21(1), 32–40.
[^3]: Cheng, Y. (1995). *Mean shift, mode seeking, and clustering*. IEEE TPAMI, 17(8), 790–799; Comaniciu, D., & Meer, P. (2002). *Mean shift: A robust approach toward feature space analysis*. IEEE TPAMI, 24(5), 603–619.
[^morse_ms]: Under smooth [Morse-theory](https://en.wikipedia.org/wiki/Morse_theory) regularity assumptions, the basins of attraction are the ascending manifolds of local maxima and their common boundaries are the stable manifolds of index-$1$ saddle points; see Arias-Castro, Mason, & Pelletier (2016).
[^4]: Arias-Castro, E., Mason, D., & Pelletier, B. (2016). *On the estimation of the gradient lines of a density and the consistency of the mean-shift algorithm*. Journal of Machine Learning Research, 17(43), 1–28.
[^5]: Carreira-Perpiñán, M. Á. (2006). *Fast nonparametric clustering with Gaussian blurring mean-shift*. Proceedings of the 23rd International Conference on Machine Learning (ICML), 153–160.
[^env]: Measured on Apple Silicon (macOS arm64, 18 logical cores), Python 3.12, scikit-learn, Rust `--release`, single-threaded `float64` (`just bench-data apps --only mean_shift`).
