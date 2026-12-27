/**
 * Live WebAssembly interactive SVG widgets for spatial-trees application guides:
 *   - data-app-widget="mean-shift": live WASM FMM integral curves gamma_i(t) with h & t sliders
 *   - data-app-widget="ms-convergence": live WASM mean-shift mode & saddle-basin convergence (n -> 1024)
 *   - data-app-widget="kde": live WASM dual-tree FMM KDE with continuous h slider & 1D slice
 *   - data-app-widget="spanner": live WASM SplitTree t-spanner (greedy/pruned/wspd/mst) & routing
 *   - data-app-widget="cluster-tree": live WASM mutual-reachability cluster tree + FOSC across 5 datasets
 *   - data-app-widget="rsl-convergence": live WASM 2D/1D RSL vs. single-linkage convergence (n -> 1024)
 */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const PALETTE = ["#dc2626", "#2563eb", "#0d9488", "#d97706", "#7c3aed", "#db2777"];
  const SCRIPT_URL =
    (typeof document !== "undefined" && document.currentScript && document.currentScript.src) ||
    (typeof window !== "undefined" ? window.location.href : "");

  /* -------------------------------------------------------------------------
   * Lazy WebAssembly Submodule Loader (zero bundler, per-family tree-shaking)
   * ---------------------------------------------------------------------- */
  const wasmCache = new Map();

  function loadWasm(submodule) {
    if (!wasmCache.has(submodule)) {
      const url = new URL(`../assets/wasm/${submodule}/spatial_trees_wasm.js`, SCRIPT_URL).href;
      const promise = import(url).then(async (mod) => {
        await mod.default();
        return mod;
      });
      wasmCache.set(submodule, promise);
    }
    return wasmCache.get(submodule);
  }

  /* -------------------------------------------------------------------------
   * DOM, SVG, & Projection Helpers
   * ---------------------------------------------------------------------- */
  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
    }
    return node;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function makeButton(label, active, onClick) {
    const b = el("button", "aw-btn" + (active ? " aw-btn-active" : ""), label);
    b.type = "button";
    b.addEventListener("click", onClick);
    return b;
  }

  function makeToggle(label, checked, onChange) {
    const wrap = el("label", "aw-toggle");
    const inp = document.createElement("input");
    inp.type = "checkbox";
    inp.checked = checked;
    inp.addEventListener("change", () => onChange(inp.checked));
    wrap.appendChild(inp);
    wrap.appendChild(document.createTextNode(label));
    return wrap;
  }

  function mapProjector(xMin, xMax, yMin, yMax, ox, oy, w, h) {
    const sx = Math.max(xMax - xMin, 1e-9);
    const sy = Math.max(yMax - yMin, 1e-9);
    const sc = Math.min(w / sx, h / sy);
    const padX = ox + (w - sx * sc) * 0.5;
    const padY = oy + (h - sy * sc) * 0.5;
    return {
      sc,
      px: (x) => padX + (x - xMin) * sc,
      py: (y) => padY + (yMax - y) * sc,
      invY: (svgY) => yMax - (svgY - padY) / sc,
    };
  }

  function showLoading(host, label) {
    host.innerHTML = "";
    host.classList.add("aw-card");
    const msg = el("div", "aw-stats", label || "Loading WebAssembly module…");
    host.appendChild(msg);
  }

  function showError(host, err) {
    host.innerHTML = "";
    host.classList.add("aw-card");
    const msg = el("div", "aw-stats", `WebAssembly initialization failed: ${err}`);
    host.appendChild(msg);
  }

  /* -------------------------------------------------------------------------
   * Smooth Colored Gradient Surface Helper (matches Kernel Sums playground)
   * ---------------------------------------------------------------------- */
  function heatColor(t) {
    const x = Math.max(0, Math.min(1, t));
    const stops = [
      [244, 247, 252],
      [153, 216, 224],
      [45, 168, 154],
      [245, 158, 11],
      [220, 38, 38],
    ];
    const scaled = x * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - idx;
    const a = stops[idx],
      b = stops[idx + 1];
    return [
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f),
    ];
  }

  function renderSmoothSurface(parent, vals, nx, ny, x0, y0, w, h, alpha) {
    const canvas = document.createElement("canvas");
    if (!canvas || typeof canvas.getContext !== "function") return;
    canvas.width = nx;
    canvas.height = ny;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(nx, ny);
    let minV = Infinity,
      maxV = -Infinity;
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const span = Math.max(maxV - minV, 1e-12);
    const aByte = Math.round(Math.max(0, Math.min(1, alpha)) * 255);
    for (let gy = 0; gy < ny; gy++) {
      for (let gx = 0; gx < nx; gx++) {
        // Flip y so gy = 0 (yMin) sits at the bottom of the surface
        const v = vals[(ny - 1 - gy) * nx + gx];
        const t = (v - minV) / span;
        const [r, g, b] = heatColor(Math.pow(t, 0.85));
        const off = (gy * nx + gx) * 4;
        img.data[off] = r;
        img.data[off + 1] = g;
        img.data[off + 2] = b;
        img.data[off + 3] = aByte;
      }
    }
    ctx.putImageData(img, 0, 0);
    parent.appendChild(
      svgEl("image", {
        href: canvas.toDataURL(),
        x: x0.toFixed(1),
        y: y0.toFixed(1),
        width: w.toFixed(1),
        height: h.toFixed(1),
        preserveAspectRatio: "none",
        style: "image-rendering:auto",
      })
    );
  }

  /* -------------------------------------------------------------------------
   * Deterministic PRNG & Synthetic Dataset Generators (matching spatial_trees.data)
   * ---------------------------------------------------------------------- */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng) {
    const u = Math.max(1e-12, rng());
    const v = rng();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function boundsOf(pts, pad) {
    let xMin = Infinity,
      xMax = -Infinity,
      yMin = Infinity,
      yMax = -Infinity;
    for (let i = 0; i < pts.length; i += 2) {
      const x = pts[i],
        y = pts[i + 1];
      if (x < xMin) xMin = x;
      if (x > xMax) xMax = x;
      if (y < yMin) yMin = y;
      if (y > yMax) yMax = y;
    }
    return { xMin: xMin - pad, xMax: xMax + pad, yMin: yMin - pad, yMax: yMax + pad };
  }

  function genFourGaussianModes(n, seed) {
    const rng = mulberry32(seed);
    const centers = [
      [-2.8, -1.9],
      [2.7, -1.6],
      [2.3, 2.5],
      [-2.3, 2.2],
    ];
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      const c = centers[Math.floor(rng() * 4)];
      pts[2 * i] = c[0] + randn(rng) * 0.72;
      pts[2 * i + 1] = c[1] + randn(rng) * 0.72;
    }
    return pts;
  }

  function genTwoMoons(n, noise, seed) {
    const rng = mulberry32(seed);
    const n1 = Math.floor(n / 2);
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      const ang = Math.max(0.12, Math.min(Math.PI - 0.12, 0.5 * Math.PI + randn(rng) * 0.65));
      if (i < n1) {
        pts[2 * i] = 2.6 * Math.cos(ang) - 0.9 + randn(rng) * noise;
        pts[2 * i + 1] = 2.2 * Math.sin(ang) - 0.2 + randn(rng) * noise;
      } else {
        pts[2 * i] = 2.6 * Math.cos(ang) + 0.9 + randn(rng) * noise;
        pts[2 * i + 1] = -2.2 * Math.sin(ang) + 0.6 + randn(rng) * noise;
      }
    }
    return pts;
  }

  function genMultiDensityBlobs(n, seed) {
    const rng = mulberry32(seed);
    const nArc = Math.round(0.325 * n);
    const nBlob = Math.round(0.225 * n);
    const pts = new Float64Array(n * 2);
    let k = 0;
    for (let i = 0; i < nArc; i++, k++) {
      const t = rng() * Math.PI;
      pts[2 * k] = Math.cos(t) + randn(rng) * 0.08;
      pts[2 * k + 1] = Math.sin(t) + randn(rng) * 0.08;
    }
    for (let i = 0; i < nArc; i++, k++) {
      const t = rng() * Math.PI;
      pts[2 * k] = 1.0 - Math.cos(t) + randn(rng) * 0.08;
      pts[2 * k + 1] = 0.45 - Math.sin(t) + randn(rng) * 0.08;
    }
    for (let i = 0; i < nBlob; i++, k++) {
      pts[2 * k] = 2.65 + randn(rng) * 0.16;
      pts[2 * k + 1] = 0.55 + randn(rng) * 0.16;
    }
    for (; k < n; k++) {
      pts[2 * k] = -1.4 + rng() * 4.7;
      pts[2 * k + 1] = -0.9 + rng() * 2.3;
    }
    return pts;
  }

  function genVariedDensity(n, seed) {
    const rng = mulberry32(seed);
    const nT = Math.round(0.3 * n);
    const nM = Math.round(0.3 * n);
    const nW = Math.round(0.3 * n);
    const pts = new Float64Array(n * 2);
    let k = 0;
    for (let i = 0; i < nT; i++, k++) {
      pts[2 * k] = -2.4 + randn(rng) * 0.16;
      pts[2 * k + 1] = 1.3 + randn(rng) * 0.16;
    }
    for (let i = 0; i < nM; i++, k++) {
      pts[2 * k] = -0.4 + randn(rng) * 0.42;
      pts[2 * k + 1] = -1.2 + randn(rng) * 0.42;
    }
    for (let i = 0; i < nW; i++, k++) {
      pts[2 * k] = 2.6 + randn(rng) * 0.85;
      pts[2 * k + 1] = 0.7 + randn(rng) * 0.85;
    }
    for (; k < n; k++) {
      pts[2 * k] = -3.4 + rng() * 7.8;
      pts[2 * k + 1] = -2.5 + rng() * 5.2;
    }
    return pts;
  }

  function genConcentricRings(n, innerR, outerR, noise, seed) {
    const rng = mulberry32(seed);
    const nIn = Math.round(0.4 * n);
    const nOut = n - nIn;
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < nIn; i++) {
      const t = (2.0 * Math.PI * i) / nIn + randn(rng) * 0.04;
      pts[2 * i] = innerR * Math.cos(t) + randn(rng) * noise;
      pts[2 * i + 1] = innerR * Math.sin(t) + randn(rng) * noise;
    }
    for (let i = 0; i < nOut; i++) {
      const t = (2.0 * Math.PI * i) / nOut + randn(rng) * 0.03;
      const idx = nIn + i;
      pts[2 * idx] = outerR * Math.cos(t) + randn(rng) * noise;
      pts[2 * idx + 1] = outerR * Math.sin(t) + randn(rng) * noise;
    }
    return pts;
  }

  function genClusterableShapes(n, seed) {
    const rng = mulberry32(seed);
    const n1 = Math.round(0.19 * n),
      n2 = Math.round(0.19 * n),
      n3 = Math.round(0.18 * n),
      n4 = Math.round(0.15 * n),
      n5 = Math.round(0.14 * n);
    const pts = new Float64Array(n * 2);
    let k = 0;
    for (let i = 0; i < n1; i++, k++) {
      const t = 0.08 * Math.PI + (0.84 * Math.PI * i) / Math.max(1, n1 - 1);
      pts[2 * k] = -2.4 + 1.15 * Math.cos(t) + randn(rng) * 0.09;
      pts[2 * k + 1] = 0.7 + 1.05 * Math.sin(t) + randn(rng) * 0.09;
    }
    for (let i = 0; i < n2; i++, k++) {
      const t = 0.08 * Math.PI + (0.84 * Math.PI * i) / Math.max(1, n2 - 1);
      pts[2 * k] = -1.35 - 1.15 * Math.cos(t) + randn(rng) * 0.09;
      pts[2 * k + 1] = 0.85 - 1.05 * Math.sin(t) + randn(rng) * 0.09;
    }
    for (let i = 0; i < n3; i++, k++) {
      const u = -1.0 + 2.0 * rng();
      const v = randn(rng) * 0.14;
      pts[2 * k] = 1.25 + 1.25 * u - 0.5 * v;
      pts[2 * k + 1] = -1.35 + 0.55 * u + 0.9 * v;
    }
    for (let i = 0; i < n4; i++, k++) {
      pts[2 * k] = 1.85 + randn(rng) * 0.22;
      pts[2 * k + 1] = 1.45 + randn(rng) * 0.22;
    }
    for (let i = 0; i < n5; i++, k++) {
      pts[2 * k] = 3.15 + randn(rng) * 0.44;
      pts[2 * k + 1] = 0.15 + randn(rng) * 0.44;
    }
    for (; k < n; k++) {
      pts[2 * k] = -3.8 + rng() * 8.1;
      pts[2 * k + 1] = -2.6 + rng() * 5.0;
    }
    return pts;
  }

  function genChameleonShapes(n, seed) {
    const rng = mulberry32(seed);
    const nW = Math.round(0.2 * n),
      nC = Math.round(0.18 * n),
      nCore = Math.round(0.11 * n),
      nBar = Math.round(0.15 * n),
      nB1 = Math.round(0.11 * n),
      nB2 = Math.round(0.11 * n);
    const pts = new Float64Array(n * 2);
    let k = 0;
    for (let i = 0; i < nW; i++, k++) {
      const x = -3.6 + (4.0 * i) / Math.max(1, nW - 1);
      pts[2 * k] = x + randn(rng) * 0.085;
      pts[2 * k + 1] = -1.65 + 0.55 * Math.sin(2.1 * x) + randn(rng) * 0.085;
    }
    for (let i = 0; i < nC; i++, k++) {
      const t = 0.32 * Math.PI + (1.36 * Math.PI * i) / Math.max(1, nC - 1);
      pts[2 * k] = -2.15 + 1.15 * Math.cos(t) + randn(rng) * 0.08;
      pts[2 * k + 1] = 1.05 + 1.1 * Math.sin(t) + randn(rng) * 0.08;
    }
    for (let i = 0; i < nCore; i++, k++) {
      pts[2 * k] = -2.05 + randn(rng) * 0.22;
      pts[2 * k + 1] = 1.05 + randn(rng) * 0.22;
    }
    for (let i = 0; i < nBar; i++, k++) {
      const u = -1.0 + 2.0 * rng();
      const v = randn(rng) * 0.11;
      pts[2 * k] = 1.15 + 0.95 * u - 0.65 * v;
      pts[2 * k + 1] = 1.25 + 0.72 * u + 0.78 * v;
    }
    for (let i = 0; i < nB1; i++, k++) {
      pts[2 * k] = 2.45 + randn(rng) * 0.28;
      pts[2 * k + 1] = -0.45 + randn(rng) * 0.28;
    }
    for (let i = 0; i < nB2; i++, k++) {
      pts[2 * k] = 2.75 + randn(rng) * 0.3;
      pts[2 * k + 1] = -1.85 + randn(rng) * 0.3;
    }
    for (; k < n; k++) {
      pts[2 * k] = -4.0 + rng() * 7.8;
      pts[2 * k + 1] = -2.7 + rng() * 5.4;
    }
    return pts;
  }

  function genBivariateNormals(n, sep, std, clutterFrac, seed) {
    const rng = mulberry32(seed);
    const delta = sep / (2.0 * Math.SQRT2);
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      if (clutterFrac > 0 && rng() < clutterFrac) {
        pts[2 * i] = -3.2 + rng() * 6.4;
        pts[2 * i + 1] = -3.2 + rng() * 6.4;
      } else {
        const c = rng() < 0.5 ? 0 : 1;
        const mx = c === 0 ? -delta : delta;
        const my = c === 0 ? delta : -delta;
        pts[2 * i] = mx + randn(rng) * std;
        pts[2 * i + 1] = my + randn(rng) * std;
      }
    }
    return pts;
  }

  function genBimodal1D(n, mu, std, seed) {
    const rng = mulberry32(seed);
    const xs = new Float64Array(n);
    const jitter = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const m = rng() < 0.5 ? -mu : mu;
      xs[i] = m + randn(rng) * std;
      jitter[i] = rng();
    }
    return { xs, jitter };
  }

  function genKdeMixture(seed) {
    const rng = mulberry32(seed);
    const n = 170;
    const pts = new Float64Array(n * 2);
    let k = 0;
    for (let i = 0; i < 65; i++, k++) {
      pts[2 * k] = -2.2 + randn(rng) * 0.75;
      pts[2 * k + 1] = -1.1 + randn(rng) * 0.55;
    }
    for (let i = 0; i < 70; i++, k++) {
      pts[2 * k] = 1.9 + randn(rng) * 0.95;
      pts[2 * k + 1] = 1.3 + randn(rng) * 0.65;
    }
    for (let i = 0; i < 35; i++, k++) {
      pts[2 * k] = 1.6 + randn(rng) * 0.45;
      pts[2 * k + 1] = -1.7 + randn(rng) * 0.45;
    }
    return pts;
  }

  function genCoastalBay(n, seed) {
    const rng = mulberry32(seed);
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      const theta = 0.22 * Math.PI + ((1.56 * Math.PI) * i) / (n - 1);
      const r = 5.0 + randn(rng) * 0.22;
      pts[2 * i] = r * Math.cos(theta);
      pts[2 * i + 1] = r * Math.sin(theta);
    }
    return pts;
  }

  function genClusteredStations(n, seed) {
    const rng = mulberry32(seed);
    const centers = [
      [-4.5, -2.5],
      [4.2, -2.2],
      [3.8, 3.0],
      [-4.0, 2.8],
    ];
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      const c = centers[Math.floor(rng() * 4)];
      pts[2 * i] = c[0] + randn(rng) * 1.05;
      pts[2 * i + 1] = c[1] + randn(rng) * 1.05;
    }
    return pts;
  }

  /* -------------------------------------------------------------------------
   * Analytical Marching-Squares Contours for Bivariate Gaussian Mixtures
   * ---------------------------------------------------------------------- */
  function buildBivariateContours(sep, std, clutterFrac, xMin, xMax, yMin, yMax, sliceFrac = 0.28) {
    const delta = sep / (2.0 * Math.SQRT2);
    const mu1 = [-delta, delta];
    const mu2 = [delta, -delta];
    const nx = 44,
      ny = 44;
    const gx = new Float64Array(nx);
    const gy = new Float64Array(ny);
    for (let i = 0; i < nx; i++) gx[i] = xMin + ((xMax - xMin) * i) / (nx - 1);
    for (let j = 0; j < ny; j++) gy[j] = yMin + ((yMax - yMin) * j) / (ny - 1);

    const inv2s2 = 0.5 / (std * std);
    const norm2 = (0.5 * (1.0 - clutterFrac)) / (2.0 * Math.PI * std * std);
    const bg = clutterFrac / (6.4 * 6.4);
    const zz = new Float64Array(nx * ny);
    for (let j = 0; j < ny; j++) {
      const y = gy[j];
      for (let i = 0; i < nx; i++) {
        const x = gx[i];
        const d1 = (x - mu1[0]) ** 2 + (y - mu1[1]) ** 2;
        const d2 = (x - mu2[0]) ** 2 + (y - mu2[1]) ** 2;
        zz[j * nx + i] = bg + norm2 * (Math.exp(-inv2s2 * d1) + Math.exp(-inv2s2 * d2));
      }
    }
    const pSad = bg + 2.0 * norm2 * Math.exp(-inv2s2 * (mu1[0] ** 2 + mu1[1] ** 2));
    const pPk = bg + norm2 * (1.0 + Math.exp(-inv2s2 * sep * sep));
    const levels = [
      [bg + 0.3 * (pSad - bg), false, false],
      [pSad, true, false],
      [pSad + sliceFrac * (pPk - pSad), false, true],
      [pSad + 0.68 * (pPk - pSad), false, false],
      [pSad + 0.88 * (pPk - pSad), false, false],
    ];

    return levels.map(([level, saddle, slice]) => {
      const segs = [];
      for (let j = 0; j < ny - 1; j++) {
        const y0 = gy[j],
          y1 = gy[j + 1];
        for (let i = 0; i < nx - 1; i++) {
          const x0 = gx[i],
            x1 = gx[i + 1];
          const v00 = zz[j * nx + i] - level;
          const v10 = zz[j * nx + i + 1] - level;
          const v11 = zz[(j + 1) * nx + i + 1] - level;
          const v01 = zz[(j + 1) * nx + i] - level;
          const ptsE = [];
          if (v00 >= 0 !== v10 >= 0) ptsE.push([x0 + (v00 / (v00 - v10)) * (x1 - x0), y0]);
          if (v10 >= 0 !== v11 >= 0) ptsE.push([x1, y0 + (v10 / (v10 - v11)) * (y1 - y0)]);
          if (v11 >= 0 !== v01 >= 0) ptsE.push([x1 + (v11 / (v11 - v01)) * (x0 - x1), y1]);
          if (v01 >= 0 !== v00 >= 0) ptsE.push([x0, y1 + (v01 / (v01 - v00)) * (y0 - y1)]);
          if (ptsE.length === 2) {
            segs.push(ptsE[0][0], ptsE[0][1], ptsE[1][0], ptsE[1][1]);
          } else if (ptsE.length === 4) {
            segs.push(ptsE[0][0], ptsE[0][1], ptsE[1][0], ptsE[1][1]);
            segs.push(ptsE[2][0], ptsE[2][1], ptsE[3][0], ptsE[3][1]);
          }
        }
      }
      return { saddle, slice, level, segs };
    });
  }

  /* -------------------------------------------------------------------------
   * Fast O(n log n) Single-Linkage, Dendrogram, FOSC, & Hartigan Check Engine
   * (Operates directly on exact MST edges/weights returned by WASM)
   * ---------------------------------------------------------------------- */
  function mstToLinkage(n, edges, weights) {
    const m = weights.length;
    const order = new Int32Array(m);
    for (let i = 0; i < m; i++) order[i] = i;
    order.sort((a, b) => weights[a] - weights[b]);

    const parent = new Int32Array(2 * n - 1);
    const size = new Int32Array(2 * n - 1);
    for (let i = 0; i < n; i++) {
      parent[i] = i;
      size[i] = 1;
    }
    function find(x) {
      let r = x;
      while (parent[r] !== r) r = parent[r];
      while (x !== r) {
        const nxt = parent[x];
        parent[x] = r;
        x = nxt;
      }
      return r;
    }

    const left = new Int32Array(m);
    const right = new Int32Array(m);
    const height = new Float64Array(m);
    const mSize = new Int32Array(m);
    const edgeIdx = new Int32Array(m);

    for (let s = 0; s < m; s++) {
      const ei = order[s];
      const u = edges[2 * ei];
      const v = edges[2 * ei + 1];
      const ru = find(u);
      const rv = find(v);
      const cid = n + s;
      const a = ru < rv ? ru : rv;
      const b = ru < rv ? rv : ru;
      left[s] = a;
      right[s] = b;
      height[s] = weights[ei];
      mSize[s] = size[a] + size[b];
      edgeIdx[s] = ei;
      parent[a] = cid;
      parent[b] = cid;
      parent[cid] = cid;
      size[cid] = mSize[s];
    }
    return { n, left, right, height, size: mSize, edgeIdx };
  }

  function linkageToDendrogram(link) {
    const n = link.n;
    const m = link.height.length;
    if (n <= 1) {
      return {
        leaves: new Int32Array(n),
        xPos: new Float64Array(n),
        yPos: new Float64Array(n),
        maxH: 1,
      };
    }

    // Iterative in-order DFS to produce left-to-right leaf permutation (safe for large n)
    const leaves = new Int32Array(n);
    const xPos = new Float64Array(2 * n - 1);
    const yPos = new Float64Array(2 * n - 1);
    const root = 2 * n - 2;
    const stack = [root];
    let slot = 0;
    while (stack.length > 0) {
      const node = stack.pop();
      if (node < n) {
        leaves[slot] = node;
        xPos[node] = slot;
        yPos[node] = 0;
        slot++;
      } else {
        const s = node - n;
        // Push right first so left is visited first
        stack.push(link.right[s], link.left[s]);
      }
    }
    let maxH = 1e-9;
    for (let s = 0; s < m; s++) {
      const l = link.left[s];
      const r = link.right[s];
      const h = link.height[s];
      xPos[n + s] = 0.5 * (xPos[l] + xPos[r]);
      yPos[n + s] = h;
      if (h > maxH) maxH = h;
    }
    return { leaves, xPos, yPos, maxH };
  }

  function cutLinkage(link, threshold, minClusterSize) {
    const n = link.n;
    const parent = new Int32Array(n);
    const compSize = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      parent[i] = i;
      compSize[i] = 1;
    }
    function find(x) {
      let r = x;
      while (parent[r] !== r) r = parent[r];
      while (x !== r) {
        const nxt = parent[x];
        parent[x] = r;
        x = nxt;
      }
      return r;
    }
    const rep = new Int32Array(2 * n - 1);
    for (let i = 0; i < n; i++) rep[i] = i;
    for (let s = 0; s < link.height.length; s++) {
      const l = link.left[s];
      const r = link.right[s];
      const rl = find(rep[l]);
      const rr = find(rep[r]);
      rep[n + s] = rl;
      if (link.height[s] <= threshold && rl !== rr) {
        if (compSize[rl] < compSize[rr]) {
          parent[rl] = rr;
          compSize[rr] += compSize[rl];
          rep[n + s] = rr;
        } else {
          parent[rr] = rl;
          compSize[rl] += compSize[rr];
        }
      }
    }
    const labels = new Int32Array(n).fill(-1);
    const map = new Map();
    let cid = 0;
    for (let i = 0; i < n; i++) {
      const r = find(i);
      if (compSize[r] >= minClusterSize) {
        let lbl = map.get(r);
        if (lbl === undefined) {
          lbl = cid++;
          map.set(r, lbl);
        }
        labels[i] = lbl;
      }
    }
    return labels;
  }

  function condenseAndExtractFosc(link, minClusterSize, selection) {
    const n = link.n;
    const labels = new Int32Array(n).fill(-1);
    if (n === 0 || n < minClusterSize) return { labels, nodes: [], selectedList: [] };

    // Collect descendant leaf slices via iterative Euler tour (O(n))
    const tin = new Int32Array(2 * n - 1);
    const tout = new Int32Array(2 * n - 1);
    const orderLeaves = new Int32Array(n);
    const root = 2 * n - 2;
    const stNode = [root];
    const stPhase = [0];
    let timer = 0;
    while (stNode.length > 0) {
      const u = stNode.pop();
      const ph = stPhase.pop();
      if (u < n) {
        tin[u] = timer;
        orderLeaves[timer++] = u;
        tout[u] = timer;
      } else if (ph === 0) {
        tin[u] = timer;
        stNode.push(u, link.right[u - n], link.left[u - n]);
        stPhase.push(1, 0, 0);
      } else {
        tout[u] = timer;
      }
    }

    function nodeSize(u) {
      return u < n ? 1 : link.size[u - n];
    }

    // Build condensed tree top-down
    const nodes = [
      { id: 0, parent: -1, children: [], birthLam: 0, splitLam: 0, size: n, stab: 0, pts: [] },
    ];
    const queue = [[root, 0]];
    while (queue.length > 0) {
      const [u, cid] = queue.pop();
      if (u < n) {
        nodes[cid].pts.push([u, nodes[cid].birthLam]);
        continue;
      }
      const s = u - n;
      const w = link.height[s];
      const lam = w > 1e-12 ? 1.0 / w : 1e12;
      const l = link.left[s];
      const r = link.right[s];
      const sl = nodeSize(l);
      const sr = nodeSize(r);
      if (sl >= minClusterSize && sr >= minClusterSize) {
        const cl = nodes.length;
        nodes.push({
          id: cl,
          parent: cid,
          children: [],
          birthLam: lam,
          splitLam: 0,
          size: sl,
          stab: 0,
          pts: [],
        });
        const cr = nodes.length;
        nodes.push({
          id: cr,
          parent: cid,
          children: [],
          birthLam: lam,
          splitLam: 0,
          size: sr,
          stab: 0,
          pts: [],
        });
        nodes[cid].splitLam = lam;
        nodes[cid].children.push(cl, cr);
        // Descendants that stay until split contribute (lam - birthLam)
        nodes[cid].stab += (sl + sr) * Math.max(0, lam - nodes[cid].birthLam);
        queue.push([l, cl], [r, cr]);
      } else if (sl >= minClusterSize) {
        for (let t = tin[r]; t < tout[r]; t++) {
          nodes[cid].pts.push([orderLeaves[t], lam]);
          nodes[cid].stab += Math.max(0, lam - nodes[cid].birthLam);
        }
        queue.push([l, cid]);
      } else if (sr >= minClusterSize) {
        for (let t = tin[l]; t < tout[l]; t++) {
          nodes[cid].pts.push([orderLeaves[t], lam]);
          nodes[cid].stab += Math.max(0, lam - nodes[cid].birthLam);
        }
        queue.push([r, cid]);
      } else {
        for (let t = tin[u]; t < tout[u]; t++) {
          nodes[cid].pts.push([orderLeaves[t], lam]);
          nodes[cid].stab += Math.max(0, lam - nodes[cid].birthLam);
        }
      }
    }

    const numC = nodes.length;
    if (numC === 1) return { labels, nodes, selectedList: [] };

    // Bottom-up FOSC dynamic program
    const selected = new Uint8Array(numC);
    const bestScore = new Float64Array(numC);
    for (let c = numC - 1; c >= 0; c--) {
      const nd = nodes[c];
      const obj = selection === "leaf" ? (nd.children.length === 0 ? 1.0 : 0.0) : nd.stab;
      if (nd.children.length === 0) {
        bestScore[c] = obj;
        selected[c] = 1;
      } else {
        let childSum = 0;
        for (const ch of nd.children) childSum += bestScore[ch];
        if (c > 0 && selection !== "leaf" && obj >= childSum) {
          bestScore[c] = obj;
          selected[c] = 1;
          const dStack = [...nd.children];
          while (dStack.length > 0) {
            const d = dStack.pop();
            selected[d] = 0;
            for (const g of nodes[d].children) dStack.push(g);
          }
        } else {
          bestScore[c] = childSum;
        }
      }
    }

    // Assign flat labels from selected valid clusters
    const selectedList = [];
    let nextLbl = 0;
    for (let c = 1; c < numC; c++) {
      if (!selected[c]) continue;
      selectedList.push(c);
      const lbl = nextLbl++;
      const dStack = [c];
      while (dStack.length > 0) {
        const u = dStack.pop();
        for (const [pt] of nodes[u].pts) labels[pt] = lbl;
        for (const ch of nodes[u].children) dStack.push(ch);
      }
    }
    return { labels, nodes, selectedList };
  }

  function renderCondensedTreePanel(svg, x0, y0, w, h, title, nodes, selectedList) {
    svg.appendChild(
      svgEl("rect", {
        x: x0,
        y: y0,
        width: w,
        height: h,
        rx: 7,
        fill: "#f8fafc",
        stroke: "#e2e8f0",
      })
    );
    const hdr = svgEl("text", {
      x: x0 + w * 0.5,
      y: y0 + 18,
      "text-anchor": "middle",
      "font-family": "Inter,system-ui,sans-serif",
      "font-size": 11.0,
      "font-weight": 600,
      fill: "#0f172a",
    });
    hdr.textContent = title;
    svg.appendChild(hdr);
    if (!nodes || nodes.length === 0) return;

    const m = nodes.length;
    const xPos = new Float64Array(m);
    const leaves = [];
    const st = [0];
    while (st.length > 0) {
      const cid = st.pop();
      const kids = nodes[cid].children;
      if (!kids.length) leaves.push(cid);
      else for (let j = kids.length - 1; j >= 0; j--) st.push(kids[j]);
    }
    let totW = 0;
    for (const c of leaves) totW += Math.max(1, nodes[c].size);
    let cur = 0;
    for (const c of leaves) {
      const wt = Math.max(1, nodes[c].size);
      xPos[c] = (cur + 0.5 * wt) / Math.max(totW, 1);
      cur += wt;
    }
    for (let c = m - 1; c >= 0; c--) {
      const kids = nodes[c].children;
      if (kids.length) {
        let sx = 0;
        for (const k of kids) sx += xPos[k];
        xPos[c] = sx / kids.length;
      }
    }

    // Build taper profiles & find max finite lambda
    const profiles = [];
    const deaths = new Float64Array(m);
    let maxLam = 1e-6;
    let maxSz = 1;
    for (let c = 0; c < m; c++) {
      const nd = nodes[c];
      if (nd.size > maxSz) maxSz = nd.size;
      const lams = nd.pts.map((p) => p[1]).sort((a, b) => a - b);
      let rem = nd.size;
      const prof = [[nd.birthLam, rem]];
      let i = 0;
      while (i < lams.length) {
        const lv = Math.max(lams[i], nd.birthLam);
        let cnt = 0;
        while (i < lams.length && Math.abs(lams[i] - lv) <= 1e-12) {
          cnt++;
          i++;
        }
        prof.push([lv, rem]);
        rem = Math.max(0, rem - cnt);
        prof.push([lv, rem]);
      }
      if (nd.children.length) {
        const death = Math.max(nd.splitLam, prof[prof.length - 1][0]);
        let childMass = 0;
        for (const k of nd.children) childMass += nodes[k].size;
        prof.push([death, childMass]);
        deaths[c] = death;
      } else {
        deaths[c] = prof[prof.length - 1][0];
      }
      if (isFinite(deaths[c]) && deaths[c] > maxLam) maxLam = deaths[c];
      profiles.push(prof);
    }

    const padL = 42,
      padR = 16,
      padT = 34,
      padB = 18;
    const uw = w - padL - padR,
      uh = h - padT - padB;
    const mx = (xv) => x0 + padL + xv * uw;
    const my = (lv) => y0 + padT + Math.min(1, lv / maxLam) * uh;
    const maxHalfW = Math.min(16, (0.34 * uw) / Math.max(leaves.length, 1) + 6);

    // Clean vertical lambda axis (no gridlines)
    const axX = x0 + padL - 7;
    svg.appendChild(
      svgEl("line", {
        x1: axX.toFixed(1),
        y1: (y0 + padT).toFixed(1),
        x2: axX.toFixed(1),
        y2: (y0 + padT + uh).toFixed(1),
        stroke: "#94a3b8",
        "stroke-width": 1.0,
      })
    );
    for (const frac of [0, 0.5, 1]) {
      const lv = frac * maxLam;
      const py = my(lv);
      svg.appendChild(
        svgEl("line", {
          x1: (axX - 3).toFixed(1),
          y1: py.toFixed(1),
          x2: axX.toFixed(1),
          y2: py.toFixed(1),
          stroke: "#94a3b8",
          "stroke-width": 1.0,
        })
      );
      const tl = svgEl("text", {
        x: (axX - 5).toFixed(1),
        y: (py + 3).toFixed(1),
        "text-anchor": "end",
        "font-family": "JetBrains Mono,monospace",
        "font-size": 8.0,
        fill: "#64748b",
      });
      tl.textContent = lv < 10 ? lv.toFixed(1) : lv.toFixed(0);
      svg.appendChild(tl);
    }
    const axLbl = svgEl("text", {
      x: (x0 + 8).toFixed(1),
      y: (y0 + 28).toFixed(1),
      "font-family": "Inter,system-ui,sans-serif",
      "font-size": 8.3,
      fill: "#64748b",
    });
    axLbl.textContent = "λ = 1/d ↓";
    svg.appendChild(axLbl);

    // Horizontal split bars
    for (const nd of nodes) {
      if (!nd.children.length) continue;
      let xl = Infinity,
        xr = -Infinity;
      for (const k of nd.children) {
        if (xPos[k] < xl) xl = xPos[k];
        if (xPos[k] > xr) xr = xPos[k];
      }
      const py = my(nd.splitLam);
      svg.appendChild(
        svgEl("line", {
          x1: mx(xl).toFixed(1),
          y1: py.toFixed(1),
          x2: mx(xr).toFixed(1),
          y2: py.toFixed(1),
          stroke: "#475569",
          "stroke-width": 1.35,
        })
      );
    }

    // Tapered ribbons + selection ovals
    const selMap = new Map();
    (selectedList || []).forEach((cid, idx) => selMap.set(cid, idx));
    for (let c = 0; c < m; c++) {
      const cx = mx(xPos[c]);
      const prof = profiles[c];
      const leftPts = [];
      const rightPts = [];
      for (let i = 0; i < prof.length; i++) {
        const [lv, sz] = prof[i];
        const hw = Math.max(1.5, (sz / maxSz) * maxHalfW);
        const py = my(lv).toFixed(1);
        leftPts.push(`${(cx - hw).toFixed(1)},${py}`);
        rightPts.push(`${(cx + hw).toFixed(1)},${py}`);
      }
      rightPts.reverse();
      const [r, g, b] = heatColor(0.2 + 0.78 * (nodes[c].size / maxSz));
      svg.appendChild(
        svgEl("polygon", {
          points: leftPts.concat(rightPts).join(" "),
          fill: `rgb(${r},${g},${b})`,
          "fill-opacity": 0.84,
          stroke: "#ffffff",
          "stroke-width": 0.55,
        })
      );
      if (selMap.has(c)) {
        const yTop = my(nodes[c].birthLam);
        const yBot = my(deaths[c]);
        const rx = Math.max(9, (nodes[c].size / maxSz) * maxHalfW + 5);
        const ry = Math.max(8, 0.5 * (yBot - yTop) + 4);
        svg.appendChild(
          svgEl("ellipse", {
            cx: cx.toFixed(1),
            cy: (0.5 * (yTop + yBot)).toFixed(1),
            rx: rx.toFixed(1),
            ry: ry.toFixed(1),
            fill: "none",
            stroke: PALETTE[selMap.get(c) % PALETTE.length],
            "stroke-width": 2.0,
          })
        );
      }
    }
  }

  /**
   * Computes exact O(n) Hartigan consistency (A_n ∩ A'_n = ∅) and empirical k-NN density
   * merge height λ̂_n(A, A') between the true high-density clusters A (coreMask == 1)
   * and A' (coreMask == 2).
   */
  function analyzeHartiganAndMerge(n, dim, kVal, link, coreMask) {
    const hasA = new Uint8Array(2 * n - 1);
    const hasB = new Uint8Array(2 * n - 1);
    const countA = new Int32Array(2 * n - 1);
    const countB = new Int32Array(2 * n - 1);
    let totA = 0,
      totB = 0;
    for (let i = 0; i < n; i++) {
      if (coreMask[i] === 1) {
        hasA[i] = 1;
        countA[i] = 1;
        totA++;
      } else if (coreMask[i] === 2) {
        hasB[i] = 1;
        countB[i] = 1;
        totB++;
      }
    }

    // Unit d-ball volume v_1 = 2, v_2 = pi; unbiased k-NN density uses max(k - 1, 1)
    const vd = dim === 1 ? 2.0 : Math.PI;
    const effK = Math.max(kVal - 1, 1);
    const toDensity = (w) => effK / (n * vd * Math.pow(Math.max(w, 1e-9), dim));

    let lcaA = -1,
      lcaB = -1,
      lcaAB = -1;
    const mergeDens = new Float64Array(link.height.length);
    for (let s = 0; s < link.height.length; s++) {
      const l = link.left[s];
      const r = link.right[s];
      const u = n + s;
      countA[u] = countA[l] + countA[r];
      countB[u] = countB[l] + countB[r];
      hasA[u] = hasA[l] | hasA[r];
      hasB[u] = hasB[l] | hasB[r];
      mergeDens[s] = toDensity(link.height[s]);
      if (lcaA < 0 && totA > 0 && countA[u] === totA) lcaA = u;
      if (lcaB < 0 && totB > 0 && countB[u] === totB) lcaB = u;
      if (lcaAB < 0 && totA > 0 && totB > 0 && hasA[u] && hasB[u]) lcaAB = u;
    }

    const hartiganDisjoint =
      totA > 0 && totB > 0 && lcaA >= 0 && lcaB >= 0 && hasB[lcaA] === 0 && hasA[lcaB] === 0;
    // Merge height λ̂_n(A, A'): density level at the first merge connecting any point of A to A'
    const mergeLambda = lcaAB >= n ? mergeDens[lcaAB - n] : 0;

    // Leaf birth density estimate: maximum incident merge density (tight upper bound at each leaf)
    const leafDens = new Float64Array(n);
    for (let s = 0; s < link.height.length; s++) {
      const l = link.left[s];
      const r = link.right[s];
      const dVal = mergeDens[s];
      if (l < n && dVal > leafDens[l]) leafDens[l] = dVal;
      if (r < n && dVal > leafDens[r]) leafDens[r] = dVal;
    }

    return {
      hartiganDisjoint,
      lcaA,
      lcaB,
      lcaAB,
      mergeLambda,
      mergeDens,
      leafDens,
      hasA,
      hasB,
    };
  }

  /**
   * Renders a density-aligned cluster tree (vertical axis = empirical density λ̂ increasing upward)
   * with leaves colored by TRUE high-density clusters A (blue) and A' (red) and brackets showing
   * the minimal empirical clusters A_n = LCA(A ∩ X_n) and A'_n = LCA(A' ∩ X_n).
   */
  function renderDensityAlignedTree(
    svg,
    x0,
    y0,
    w,
    h,
    title,
    link,
    dend,
    coreMask,
    analysis,
    maxDens,
    trueSaddle,
    sliceLevel
  ) {
    svg.appendChild(
      svgEl("rect", {
        x: x0,
        y: y0,
        width: w,
        height: h,
        rx: 7,
        fill: "#f8fafc",
        stroke: "#e2e8f0",
      })
    );
    const hdr = svgEl("text", {
      x: x0 + w * 0.5,
      y: y0 + 18,
      "text-anchor": "middle",
      "font-family": "Inter,system-ui,sans-serif",
      "font-size": 10.8,
      "font-weight": 600,
      fill: "#0f172a",
    });
    hdr.textContent = title;
    svg.appendChild(hdr);

    const n = link.n;
    const dx0 = x0 + 34,
      dw = w - 48,
      dyTop = y0 + 34,
      dyBot = y0 + h - 30,
      dh = dyBot - dyTop;
    const maxX = Math.max(n - 1, 1);
    const mapX = (xv) => dx0 + (xv / maxX) * dw;
    const mapY = (lv) => dyBot - Math.min(1.0, Math.max(0.0, lv / maxDens)) * dh;

    // Clean vertical density axis (λ increasing upward)
    svg.appendChild(
      svgEl("line", {
        x1: (dx0 - 6).toFixed(1),
        y1: dyTop.toFixed(1),
        x2: (dx0 - 6).toFixed(1),
        y2: dyBot.toFixed(1),
        stroke: "#cbd5e1",
        "stroke-width": 1.0,
      })
    );
    for (const frac of [0, 0.5, 1]) {
      const lv = frac * maxDens;
      const py = mapY(lv);
      const tl = svgEl("text", {
        x: (dx0 - 9).toFixed(1),
        y: (py + 3).toFixed(1),
        "text-anchor": "end",
        "font-family": "JetBrains Mono,monospace",
        "font-size": 7.8,
        fill: "#64748b",
      });
      tl.textContent = lv < 0.1 ? lv.toFixed(3) : lv.toFixed(2);
      svg.appendChild(tl);
    }

    // Reference horizontal lines: true saddle λ* (amber) and slice λ₀ (slate-blue dotted)
    if (sliceLevel > 0) {
      const sy0 = mapY(sliceLevel);
      svg.appendChild(
        svgEl("line", {
          x1: (dx0 - 4).toFixed(1),
          y1: sy0.toFixed(1),
          x2: (dx0 + dw + 4).toFixed(1),
          y2: sy0.toFixed(1),
          stroke: "#64748b",
          "stroke-width": 0.9,
          "stroke-dasharray": "2 3",
          opacity: 0.6,
        })
      );
    }
    const syStar = mapY(trueSaddle);
    svg.appendChild(
      svgEl("line", {
        x1: (dx0 - 4).toFixed(1),
        y1: syStar.toFixed(1),
        x2: (dx0 + dw + 4).toFixed(1),
        y2: syStar.toFixed(1),
        stroke: "#d97706",
        "stroke-width": 1.35,
        "stroke-dasharray": "4 3",
        opacity: 0.9,
      })
    );

    // Node vertical coordinates in density units (leaves at leafDens, merges at mergeDens)
    const nodeY = new Float64Array(2 * n - 1);
    for (let i = 0; i < n; i++) nodeY[i] = analysis.leafDens[i];
    for (let s = 0; s < link.height.length; s++) nodeY[n + s] = analysis.mergeDens[s];

    // Batched inverted-U connectors (density increases upward, so children sit ABOVE their merge!)
    const segBlue = [];
    const segRed = [];
    const segGray = [];
    for (let s = 0; s < link.height.length; s++) {
      const l = link.left[s];
      const r = link.right[s];
      const u = n + s;
      const xl = mapX(dend.xPos[l]).toFixed(1);
      const xr = mapX(dend.xPos[r]).toFixed(1);
      const yl = mapY(nodeY[l]).toFixed(1);
      const yr = mapY(nodeY[r]).toFixed(1);
      const ym = mapY(nodeY[u]).toFixed(1);
      const seg = `M${xl},${yl}V${ym}H${xr}V${yr}`;
      const aOnly = analysis.hasA[u] && !analysis.hasB[u];
      const bOnly = analysis.hasB[u] && !analysis.hasA[u];
      if (aOnly) segBlue.push(seg);
      else if (bOnly) segRed.push(seg);
      else segGray.push(seg);
    }

    const thinW = n > 500 ? 0.55 : 0.78;
    const boldW = n > 500 ? 0.78 : 1.05;
    if (segGray.length > 0) {
      svg.appendChild(
        svgEl("path", {
          d: segGray.join(""),
          fill: "none",
          stroke: "#94a3b8",
          "stroke-width": thinW,
          opacity: 0.36,
        })
      );
    }
    if (segBlue.length > 0) {
      svg.appendChild(
        svgEl("path", {
          d: segBlue.join(""),
          fill: "none",
          stroke: "#2563eb",
          "stroke-width": boldW,
          opacity: 0.86,
        })
      );
    }
    if (segRed.length > 0) {
      svg.appendChild(
        svgEl("path", {
          d: segRed.join(""),
          fill: "none",
          stroke: "#dc2626",
          "stroke-width": boldW,
          opacity: 0.86,
        })
      );
    }

    // Highlight empirical merge point λ̂_n(A, A') between A and A'
    if (analysis.lcaAB >= n) {
      const mx = mapX(dend.xPos[analysis.lcaAB]);
      const my = mapY(analysis.mergeLambda);
      svg.appendChild(
        svgEl("line", {
          x1: (dx0 - 4).toFixed(1),
          y1: my.toFixed(1),
          x2: (dx0 + dw + 4).toFixed(1),
          y2: my.toFixed(1),
          stroke: "#0f172a",
          "stroke-width": 1.1,
          "stroke-dasharray": "2 2",
          opacity: 0.7,
        })
      );
      svg.appendChild(
        svgEl("circle", {
          cx: mx.toFixed(1),
          cy: my.toFixed(1),
          r: 4.0,
          fill: "#f59e0b",
          stroke: "#0f172a",
          "stroke-width": 1.2,
        })
      );
    }

    // Batched ground-truth leaf color strip along bottom (blue = A, red = A', gray = valley/tail)
    const ticksA = [],
      ticksB = [],
      ticksG = [];
    let minSlotA = n,
      maxSlotA = -1,
      minSlotB = n,
      maxSlotB = -1;
    for (let slot = 0; slot < n; slot++) {
      const ptIdx = dend.leaves[slot];
      const cls = coreMask[ptIdx];
      const x = mapX(slot).toFixed(1);
      const cmd = `M${x},${(dyBot + 2).toFixed(1)}V${(dyBot + 9).toFixed(1)}`;
      if (cls === 1) {
        ticksA.push(cmd);
        if (slot < minSlotA) minSlotA = slot;
        if (slot > maxSlotA) maxSlotA = slot;
      } else if (cls === 2) {
        ticksB.push(cmd);
        if (slot < minSlotB) minSlotB = slot;
        if (slot > maxSlotB) maxSlotB = slot;
      } else {
        ticksG.push(cmd);
      }
    }
    const tickW = Math.max(0.85, Math.min(2.4, dw / Math.max(n, 1)));
    for (const [arr, col, op] of [
      [ticksG, "#cbd5e1", 0.55],
      [ticksA, "#2563eb", 0.92],
      [ticksB, "#dc2626", 0.92],
    ]) {
      if (arr.length > 0) {
        svg.appendChild(
          svgEl("path", {
            d: arr.join(""),
            fill: "none",
            stroke: col,
            "stroke-width": tickW.toFixed(2),
            opacity: op,
          })
        );
      }
    }

    // Disjoint vs. overlapping brackets showing exact spans of A_n and A'_n
    const drawSpan = (loSlot, hiSlot, yLine, col, label) => {
      if (hiSlot < loSlot) return;
      const x1 = mapX(loSlot);
      const x2 = mapX(hiSlot);
      svg.appendChild(
        svgEl("path", {
          d: `M${x1.toFixed(1)},${(yLine - 3).toFixed(1)}V${yLine.toFixed(1)}H${x2.toFixed(1)}V${(yLine - 3).toFixed(1)}`,
          fill: "none",
          stroke: col,
          "stroke-width": 1.6,
        })
      );
      const lbl = svgEl("text", {
        x: (0.5 * (x1 + x2)).toFixed(1),
        y: (yLine + 9.5).toFixed(1),
        "text-anchor": "middle",
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 8.4,
        "font-weight": 700,
        fill: col,
      });
      lbl.textContent = label;
      svg.appendChild(lbl);
    };
    const overlap = !analysis.hartiganDisjoint;
    drawSpan(minSlotA, maxSlotA, dyBot + 14, "#2563eb", "Aₙ");
    drawSpan(minSlotB, maxSlotB, overlap ? dyBot + 18 : dyBot + 14, "#dc2626", "A′ₙ");

    // Compact legend tag for λ*
    const tag = svgEl("text", {
      x: (dx0 + dw + 2).toFixed(1),
      y: Math.max(dyTop + 10, syStar - 4).toFixed(1),
      "text-anchor": "end",
      "font-family": "JetBrains Mono,monospace",
      "font-size": 8.2,
      "font-weight": 700,
      fill: "#b45309",
    });
    tag.textContent = `true λ* = ${trueSaddle.toFixed(3)}`;
    svg.appendChild(tag);
  }

  /* -------------------------------------------------------------------------
   * Batched Vector SVG Helpers (O(1) DOM nodes even at n = 1024!)
   * ---------------------------------------------------------------------- */
  function renderBatchedDendrogram(svg, x0, y0, w, h, title, link, dend, labels, cutH, cutLabel) {
    svg.appendChild(
      svgEl("rect", {
        x: x0,
        y: y0,
        width: w,
        height: h,
        rx: 7,
        fill: "#f8fafc",
        stroke: "#e2e8f0",
      })
    );
    const hdr = svgEl("text", {
      x: x0 + w * 0.5,
      y: y0 + 18,
      "text-anchor": "middle",
      "font-family": "Inter,system-ui,sans-serif",
      "font-size": 11.0,
      "font-weight": 600,
      fill: "#0f172a",
    });
    hdr.textContent = title;
    svg.appendChild(hdr);

    const n = link.n;
    const dx0 = x0 + 18,
      dw = w - 36,
      dyTop = y0 + 34,
      dyBot = y0 + h - 22,
      dh = dyBot - dyTop;
    const maxX = Math.max(n - 1, 1);
    const maxH = Math.max(dend.maxH, 1e-9);
    const mapX = (xv) => dx0 + (xv / maxX) * dw;
    const mapY = (hv) => dyBot - Math.min(1, hv / maxH) * dh;

    // Group leaf ticks and U-connectors by cluster color into batched <path> strings
    const leafBuckets = new Map();
    for (let slot = 0; slot < n; slot++) {
      const ptIdx = dend.leaves[slot];
      const lbl = labels[ptIdx];
      const col = lbl < 0 ? "#cbd5e1" : PALETTE[lbl % PALETTE.length];
      let arr = leafBuckets.get(col);
      if (!arr) {
        arr = [];
        leafBuckets.set(col, arr);
      }
      const x = mapX(slot).toFixed(1);
      arr.push(`M${x},${dyBot}V${dyBot + 7}`);
    }
    const tickW = Math.max(0.85, Math.min(2.4, dw / Math.max(n, 1)));
    for (const [col, segs] of leafBuckets.entries()) {
      svg.appendChild(
        svgEl("path", {
          d: segs.join(""),
          fill: "none",
          stroke: col,
          "stroke-width": tickW.toFixed(2),
        })
      );
    }

    const nodeLbl = new Int32Array(2 * n - 1).fill(-2);
    for (let i = 0; i < n; i++) nodeLbl[i] = labels[i];
    const edgeBuckets = new Map();
    const graySegs = [];
    for (let s = 0; s < link.height.length; s++) {
      const l = link.left[s];
      const r = link.right[s];
      const same = nodeLbl[l] >= 0 && nodeLbl[l] === nodeLbl[r];
      const lbl = same ? nodeLbl[l] : -1;
      nodeLbl[n + s] = lbl;

      const xl = mapX(dend.xPos[l]).toFixed(1);
      const xr = mapX(dend.xPos[r]).toFixed(1);
      const yl = mapY(dend.yPos[l]).toFixed(1);
      const yr = mapY(dend.yPos[r]).toFixed(1);
      const yh = mapY(link.height[s]).toFixed(1);
      const seg = `M${xl},${yl}V${yh}H${xr}V${yr}`;
      if (lbl >= 0) {
        const col = PALETTE[lbl % PALETTE.length];
        let arr = edgeBuckets.get(col);
        if (!arr) {
          arr = [];
          edgeBuckets.set(col, arr);
        }
        arr.push(seg);
      } else {
        graySegs.push(seg);
      }
    }
    const thinW = n > 400 ? 0.65 : 0.82;
    const boldW = n > 400 ? 0.85 : 1.15;
    if (graySegs.length > 0) {
      svg.appendChild(
        svgEl("path", {
          d: graySegs.join(""),
          fill: "none",
          stroke: "#94a3b8",
          "stroke-width": thinW,
          opacity: 0.42,
        })
      );
    }
    for (const [col, segs] of edgeBuckets.entries()) {
      svg.appendChild(
        svgEl("path", {
          d: segs.join(""),
          fill: "none",
          stroke: col,
          "stroke-width": boldW,
          opacity: 0.88,
        })
      );
    }

    if (cutH !== null && cutH !== undefined && cutH > 0) {
      const cy = mapY(cutH);
      const cutCol = cutLabel && cutLabel.startsWith("r =") ? "#dc2626" : "#d97706";
      svg.appendChild(
        svgEl("line", {
          x1: dx0 - 4,
          y1: cy.toFixed(1),
          x2: dx0 + dw + 4,
          y2: cy.toFixed(1),
          stroke: cutCol,
          "stroke-width": 1.55,
          "stroke-dasharray": "5 3",
        })
      );
      if (cutLabel) {
        const tag = svgEl("text", {
          x: dx0 + dw - 2,
          y: Math.max(dyTop + 10, cy - 5).toFixed(1),
          "text-anchor": "end",
          "font-family": "JetBrains Mono,monospace",
          "font-size": 8.6,
          "font-weight": 700,
          fill: cutCol === "#dc2626" ? "#dc2626" : "#b45309",
        });
        tag.textContent = cutLabel;
        svg.appendChild(tag);
      }
    }
  }

  function renderBatchedDots(svg, proj, pts, n, labels, rad) {
    const buckets = new Map();
    const gray = [];
    for (let i = 0; i < n; i++) {
      const lbl = labels[i];
      const x = proj.px(pts[2 * i]).toFixed(1);
      const y = proj.py(pts[2 * i + 1]).toFixed(1);
      const cmd = `M${x},${y}h0.01`;
      if (lbl < 0) {
        gray.push(cmd);
      } else {
        const col = PALETTE[lbl % PALETTE.length];
        let arr = buckets.get(col);
        if (!arr) {
          arr = [];
          buckets.set(col, arr);
        }
        arr.push(cmd);
      }
    }
    if (gray.length > 0) {
      svg.appendChild(
        svgEl("path", {
          d: gray.join(""),
          fill: "none",
          stroke: "#94a3b8",
          "stroke-width": (Math.max(1.5, rad - 0.5) * 2).toFixed(1),
          "stroke-linecap": "round",
          opacity: 0.52,
        })
      );
    }
    for (const [col, segs] of buckets.entries()) {
      svg.appendChild(
        svgEl("path", {
          d: segs.join(""),
          fill: "none",
          stroke: col,
          "stroke-width": (rad * 2).toFixed(1),
          "stroke-linecap": "round",
          opacity: 0.86,
        })
      );
    }
  }

  /* -------------------------------------------------------------------------
   * Shared WASM Mean-Shift Runner (via wasm/kernels QuadTree)
   * ---------------------------------------------------------------------- */
  function runWasmMeanShift(mod, ptsFlat, bw, steps, mergeR, computeField) {
    const n = ptsFlat.length / 2;
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = ptsFlat[2 * i],
        y = ptsFlat[2 * i + 1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const offX = minX - 1.0;
    const offY = minY - 1.0;
    const zRef = new Float64Array(n * 2);
    const wx = new Float64Array(n);
    const wy = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const zx = ptsFlat[2 * i] - offX;
      const zy = ptsFlat[2 * i + 1] - offY;
      zRef[2 * i] = zx;
      zRef[2 * i + 1] = zy;
      wx[i] = zx;
      wy[i] = zy;
    }

    const qtDen = new mod.QuadTree(zRef, null, 10, 20);
    const qtWx = new mod.QuadTree(zRef, wx, 10, 20);
    const qtWy = new mod.QuadTree(zRef, wy, 10, 20);

    const trajs = [Float64Array.from(ptsFlat)];
    const maxSteps = [0.0];
    let zCur = Float64Array.from(zRef);

    for (let it = 0; it < steps; it++) {
      const rD = qtDen.dual_kernel_sum("gaussian", 1, 0.35, bw, zCur, false, 4);
      const rX = qtWx.dual_kernel_sum("gaussian", 1, 0.35, bw, zCur, false, 4);
      const rY = qtWy.dual_kernel_sum("gaussian", 1, 0.35, bw, zCur, false, 4);
      const den = rD.values();
      const nx = rX.values();
      const ny = rY.values();
      rD.free();
      rX.free();
      rY.free();

      const zNext = new Float64Array(n * 2);
      const world = new Float64Array(n * 2);
      let mStep = 0;
      for (let i = 0; i < n; i++) {
        const d = Math.max(den[i], 1e-300);
        const cx = nx[i] / d;
        const cy = ny[i] / d;
        const step = Math.hypot(cx - zCur[2 * i], cy - zCur[2 * i + 1]);
        if (step > mStep) mStep = step;
        zNext[2 * i] = cx;
        zNext[2 * i + 1] = cy;
        world[2 * i] = cx + offX;
        world[2 * i + 1] = cy + offY;
      }
      zCur = zNext;
      trajs.push(world);
      maxSteps.push(mStep);
      if (mStep < 2e-3) break;
    }

    const shifted = trajs[trajs.length - 1];
    // Connected-component mode merging within mergeR
    const labels = new Int32Array(n).fill(-1);
    const r2 = mergeR * mergeR;
    let cid = 0;
    for (let s = 0; s < n; s++) {
      if (labels[s] >= 0) continue;
      const st = [s];
      labels[s] = cid;
      while (st.length > 0) {
        const u = st.pop();
        const ux = shifted[2 * u],
          uy = shifted[2 * u + 1];
        for (let v = 0; v < n; v++) {
          if (labels[v] >= 0) continue;
          const dx = shifted[2 * v] - ux;
          const dy = shifted[2 * v + 1] - uy;
          if (dx * dx + dy * dy <= r2) {
            labels[v] = cid;
            st.push(v);
          }
        }
      }
      cid++;
    }
    const modes = [];
    for (let k = 0; k < cid; k++) {
      let sx = 0,
        sy = 0,
        cnt = 0;
      for (let i = 0; i < n; i++) {
        if (labels[i] === k) {
          sx += shifted[2 * i];
          sy += shifted[2 * i + 1];
          cnt++;
        }
      }
      modes.push([sx / cnt, sy / cnt, k]);
    }

    let grid = null;
    let vec = [];
    const xMin = minX - 0.85,
      xMax = maxX + 0.85,
      yMin = minY - 0.85,
      yMax = maxY + 0.85;

    if (computeField) {
      const gnx = 32,
        gny = 24;
      const gPts = new Float64Array(gnx * gny * 2);
      for (let iy = 0; iy < gny; iy++) {
        const y = yMin + ((yMax - yMin) * iy) / (gny - 1);
        for (let ix = 0; ix < gnx; ix++) {
          const x = xMin + ((xMax - xMin) * ix) / (gnx - 1);
          const idx = iy * gnx + ix;
          gPts[2 * idx] = x - offX;
          gPts[2 * idx + 1] = y - offY;
        }
      }
      const rG = qtDen.dual_kernel_sum("gaussian", 1, 0.38, bw, gPts, false, 4);
      const rawG = rG.values();
      rG.free();
      let gMax = 1e-12;
      for (let i = 0; i < rawG.length; i++) if (rawG[i] > gMax) gMax = rawG[i];
      const vals = new Float64Array(rawG.length);
      for (let i = 0; i < rawG.length; i++) vals[i] = rawG[i] / gMax;
      grid = { nx: gnx, ny: gny, vals };

      const vnx = 14,
        vny = 10;
      const vPts = new Float64Array(vnx * vny * 2);
      const vWorld = new Float64Array(vnx * vny * 2);
      for (let iy = 0; iy < vny; iy++) {
        const y = yMin + 0.3 + ((yMax - yMin - 0.6) * iy) / (vny - 1);
        for (let ix = 0; ix < vnx; ix++) {
          const x = xMin + 0.3 + ((xMax - xMin - 0.6) * ix) / (vnx - 1);
          const idx = iy * vnx + ix;
          vWorld[2 * idx] = x;
          vWorld[2 * idx + 1] = y;
          vPts[2 * idx] = x - offX;
          vPts[2 * idx + 1] = y - offY;
        }
      }
      const rvD = qtDen.dual_kernel_sum("gaussian", 1, 0.38, bw, vPts, false, 4);
      const rvX = qtWx.dual_kernel_sum("gaussian", 1, 0.38, bw, vPts, false, 4);
      const rvY = qtWy.dual_kernel_sum("gaussian", 1, 0.38, bw, vPts, false, 4);
      const vd = rvD.values(),
        vx = rvX.values(),
        vy = rvY.values();
      rvD.free();
      rvX.free();
      rvY.free();
      for (let j = 0; j < vnx * vny; j++) {
        const d = Math.max(vd[j], 1e-300);
        const sx = vx[j] / d - vPts[2 * j];
        const sy = vy[j] / d - vPts[2 * j + 1];
        const nm = Math.hypot(sx, sy);
        if (nm > 0.08) {
          vec.push([vWorld[2 * j], vWorld[2 * j + 1], sx / nm, sy / nm]);
        }
      }
    }

    qtDen.free();
    qtWx.free();
    qtWy.free();

    return { bw, xMin, xMax, yMin, yMax, grid, vec, labels, modes, trajs, maxStep: maxSteps };
  }

  /**
   * Fast bin-seeded WASM Mean-Shift for real-time sampling convergence up to n = 1024 (< 3 ms!).
   */
  function runFastSeededMeanShift(mod, ptsFlat, bw, mergeR) {
    const n = ptsFlat.length / 2;
    let minX = Infinity,
      minY = Infinity;
    for (let i = 0; i < n; i++) {
      if (ptsFlat[2 * i] < minX) minX = ptsFlat[2 * i];
      if (ptsFlat[2 * i + 1] < minY) minY = ptsFlat[2 * i + 1];
    }
    const offX = minX - 1.0;
    const offY = minY - 1.0;
    const zRef = new Float64Array(n * 2);
    const wx = new Float64Array(n);
    const wy = new Float64Array(n);
    const cellSize = Math.max(0.45, bw * 0.72);
    const binMap = new Map();
    const ptBin = new Int32Array(n);
    const seedAcc = [];

    for (let i = 0; i < n; i++) {
      const zx = ptsFlat[2 * i] - offX;
      const zy = ptsFlat[2 * i + 1] - offY;
      zRef[2 * i] = zx;
      zRef[2 * i + 1] = zy;
      wx[i] = zx;
      wy[i] = zy;
      const bx = Math.floor(zx / cellSize);
      const by = Math.floor(zy / cellSize);
      const key = `${bx},${by}`;
      let bid = binMap.get(key);
      if (bid === undefined) {
        bid = seedAcc.length;
        binMap.set(key, bid);
        seedAcc.push([0, 0, 0]);
      }
      seedAcc[bid][0] += zx;
      seedAcc[bid][1] += zy;
      seedAcc[bid][2] += 1;
      ptBin[i] = bid;
    }

    const m = seedAcc.length;
    let zSeeds = new Float64Array(m * 2);
    for (let b = 0; b < m; b++) {
      zSeeds[2 * b] = seedAcc[b][0] / seedAcc[b][2];
      zSeeds[2 * b + 1] = seedAcc[b][1] / seedAcc[b][2];
    }

    const qtDen = new mod.QuadTree(zRef, null, 12, 20);
    const qtWx = new mod.QuadTree(zRef, wx, 12, 20);
    const qtWy = new mod.QuadTree(zRef, wy, 12, 20);

    for (let it = 0; it < 24; it++) {
      const rD = qtDen.barnes_hut("gaussian", 0, 0.48, bw, zSeeds, false);
      const rX = qtWx.barnes_hut("gaussian", 0, 0.48, bw, zSeeds, false);
      const rY = qtWy.barnes_hut("gaussian", 0, 0.48, bw, zSeeds, false);
      const den = rD.values(),
        nx = rX.values(),
        ny = rY.values();
      rD.free();
      rX.free();
      rY.free();
      let maxStep = 0;
      const zNext = new Float64Array(m * 2);
      for (let b = 0; b < m; b++) {
        const d = Math.max(den[b], 1e-300);
        const cx = nx[b] / d;
        const cy = ny[b] / d;
        const st = Math.hypot(cx - zSeeds[2 * b], cy - zSeeds[2 * b + 1]);
        if (st > maxStep) maxStep = st;
        zNext[2 * b] = cx;
        zNext[2 * b + 1] = cy;
      }
      zSeeds = zNext;
      if (maxStep < 3e-3) break;
    }

    qtDen.free();
    qtWx.free();
    qtWy.free();

    const wSeeds = new Float64Array(m * 2);
    for (let b = 0; b < m; b++) {
      wSeeds[2 * b] = zSeeds[2 * b] + offX;
      wSeeds[2 * b + 1] = zSeeds[2 * b + 1] + offY;
    }

    // Merge converged seeds within mergeR
    const seedLbl = new Int32Array(m).fill(-1);
    const r2 = mergeR * mergeR;
    let cid = 0;
    for (let s = 0; s < m; s++) {
      if (seedLbl[s] >= 0) continue;
      const st = [s];
      seedLbl[s] = cid;
      while (st.length > 0) {
        const u = st.pop();
        const ux = wSeeds[2 * u],
          uy = wSeeds[2 * u + 1];
        for (let v = 0; v < m; v++) {
          if (seedLbl[v] >= 0) continue;
          const dx = wSeeds[2 * v] - ux,
            dy = wSeeds[2 * v + 1] - uy;
          if (dx * dx + dy * dy <= r2) {
            seedLbl[v] = cid;
            st.push(v);
          }
        }
      }
      cid++;
    }

    const modes = [];
    for (let k = 0; k < cid; k++) {
      let sx = 0,
        sy = 0,
        wt = 0;
      for (let b = 0; b < m; b++) {
        if (seedLbl[b] === k) {
          const c = seedAcc[b][2];
          sx += wSeeds[2 * b] * c;
          sy += wSeeds[2 * b + 1] * c;
          wt += c;
        }
      }
      modes.push([sx / wt, sy / wt]);
    }
    const labels = new Int32Array(n);
    for (let i = 0; i < n; i++) labels[i] = seedLbl[ptBin[i]];
    return { modes, labels };
  }

  /* -------------------------------------------------------------------------
   * 1. Live WASM Mean-Shift Integral Curves Widget
   * ---------------------------------------------------------------------- */
  function mountMeanShift(host) {
    showLoading(host, "Loading wasm/kernels for live Mean-Shift…");
    loadWasm("kernels")
      .then((mod) => initMeanShift(host, mod))
      .catch((err) => showError(host, err));
  }

  function initMeanShift(host, mod) {
    const presetSpecs = [
      { name: "Four Gaussian Modes", pts: genFourGaussianModes(144, 11), bw: 1.05, mergeR: 0.55 },
      { name: "Non-Convex Moons", pts: genTwoMoons(144, 0.26, 11), bw: 1.15, mergeR: 0.65 },
    ];

    let presetIdx = 0;
    let bwVal = presetSpecs[0].bw;
    let tVal = 0.0;
    let playing = false;
    let rafId = 0;
    let lastTs = 0;
    let showDensity = true;
    let showCurves = true;
    let showField = false;
    let colorBasins = true;
    let selectedIdx = -1;
    let pr = null;
    let computeMs = 0;

    host.innerHTML = "";
    host.classList.add("aw-card");

    const topBar = el("div", "aw-bar");
    const presetGroup = el("div", "aw-group");
    const presetBtns = presetSpecs.map((p, i) =>
      makeButton(p.name, i === 0, () => {
        presetIdx = i;
        bwVal = presetSpecs[i].bw;
        bwSlider.value = String(bwVal);
        selectedIdx = -1;
        tVal = 0;
        playing = false;
        recompute();
      })
    );
    presetBtns.forEach((b) => presetGroup.appendChild(b));
    topBar.appendChild(presetGroup);

    const toggleGroup = el("div", "aw-group");
    toggleGroup.appendChild(
      makeToggle("Density", showDensity, (v) => {
        showDensity = v;
        renderFrame();
      })
    );
    toggleGroup.appendChild(
      makeToggle("Integral curves", showCurves, (v) => {
        showCurves = v;
        renderFrame();
      })
    );
    toggleGroup.appendChild(
      makeToggle("Gradient ∇p̂", showField, (v) => {
        showField = v;
        renderFrame();
      })
    );
    toggleGroup.appendChild(
      makeToggle("Basin colors", colorBasins, (v) => {
        colorBasins = v;
        renderFrame();
      })
    );
    topBar.appendChild(toggleGroup);
    host.appendChild(topBar);

    const svgWrap = el("div", "aw-svg-wrap");
    const svg = svgEl("svg", {
      viewBox: "0 0 680 330",
      width: 680,
      height: 330,
      role: "img",
      "aria-label": "Live WASM mean-shift integral curves flowing toward density modes",
      class: "aw-svg",
    });
    svgWrap.appendChild(svg);
    host.appendChild(svgWrap);

    // Bandwidth slider (live WASM recomputation!)
    const bwBar = el("div", "aw-slider-bar");
    const bwLabel = el("span", "aw-slider-label");
    const bwSlider = document.createElement("input");
    bwSlider.type = "range";
    bwSlider.className = "aw-range";
    bwSlider.min = "0.55";
    bwSlider.max = "1.85";
    bwSlider.step = "0.05";
    bwSlider.value = String(bwVal);
    bwSlider.addEventListener("input", () => {
      bwVal = parseFloat(bwSlider.value);
      playing = false;
      recompute();
    });
    bwBar.appendChild(bwLabel);
    bwBar.appendChild(bwSlider);
    host.appendChild(bwBar);

    // Flow time slider t
    const sliderBar = el("div", "aw-slider-bar");
    const playBtn = makeButton("▶ Play", false, () => {
      const maxT = pr.trajs.length - 1;
      if (!playing && tVal >= maxT - 1e-4) tVal = 0;
      playing = !playing;
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
      playBtn.classList.toggle("aw-btn-active", playing);
      if (playing) {
        lastTs = performance.now();
        rafId = requestAnimationFrame(tick);
      } else if (rafId) {
        cancelAnimationFrame(rafId);
      }
    });
    const resetBtn = makeButton("↺ Reset", false, () => {
      playing = false;
      tVal = 0;
      playBtn.textContent = "▶ Play";
      playBtn.classList.remove("aw-btn-active");
      slider.value = "0";
      renderFrame();
    });
    const tLabel = el("span", "aw-slider-label", "Flow time t = 0.00");
    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "aw-range";
    slider.min = "0";
    slider.step = "0.02";
    slider.value = "0";
    slider.addEventListener("input", () => {
      playing = false;
      playBtn.textContent = "▶ Play";
      playBtn.classList.remove("aw-btn-active");
      tVal = parseFloat(slider.value);
      renderFrame();
    });
    sliderBar.appendChild(playBtn);
    sliderBar.appendChild(resetBtn);
    sliderBar.appendChild(tLabel);
    sliderBar.appendChild(slider);
    host.appendChild(sliderBar);

    const statsBar = el("div", "aw-stats");
    host.appendChild(statsBar);

    let gDensity, gField, gGhostCurves, gActiveCurves, gHighlight, gPoints, gModes;
    let proj = null;
    let pointCircles = [],
      activeLines = [],
      ghostLines = [];

    function recompute() {
      const spec = presetSpecs[presetIdx];
      const t0 = performance.now();
      pr = runWasmMeanShift(mod, spec.pts, bwVal, 32, spec.mergeR, true);
      computeMs = performance.now() - t0;
      if (tVal > pr.trajs.length - 1) tVal = pr.trajs.length - 1;
      updateControls();
      rebuildScene();
      renderFrame();
    }

    function updateControls() {
      presetBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", i === presetIdx));
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
      playBtn.classList.toggle("aw-btn-active", playing);
      bwLabel.textContent = `Bandwidth h = ${bwVal.toFixed(2)}`;
      const maxT = pr.trajs.length - 1;
      slider.max = String(maxT);
      slider.value = String(tVal);
    }

    function interpPoint(i, t) {
      const nFrames = pr.trajs.length;
      const clamped = Math.max(0, Math.min(nFrames - 1, t));
      const k0 = Math.floor(clamped);
      const k1 = Math.min(nFrames - 1, k0 + 1);
      const f = clamped - k0;
      const a = pr.trajs[k0];
      const b = pr.trajs[k1];
      return [a[2 * i] * (1 - f) + b[2 * i] * f, a[2 * i + 1] * (1 - f) + b[2 * i + 1] * f];
    }

    function rebuildScene() {
      svg.innerHTML = "";
      proj = mapProjector(pr.xMin, pr.xMax, pr.yMin, pr.yMax, 24, 18, 632, 294);

      const defs = svgEl("defs");
      const marker = svgEl("marker", {
        id: "aw-ms-arrow-" + presetIdx,
        viewBox: "0 0 8 8",
        refX: 6,
        refY: 4,
        markerWidth: 4.5,
        markerHeight: 4.5,
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1 L 7 4 L 0 7 z", fill: "#475569" }));
      defs.appendChild(marker);
      svg.appendChild(defs);

      svg.appendChild(
        svgEl("rect", {
          x: 10,
          y: 8,
          width: 660,
          height: 314,
          rx: 7,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );

      gDensity = svgEl("g");
      gField = svgEl("g");
      gGhostCurves = svgEl("g");
      gActiveCurves = svgEl("g");
      gHighlight = svgEl("g");
      gPoints = svgEl("g");
      gModes = svgEl("g");

      const g = pr.grid;
      const x0s = proj.px(pr.xMin),
        x1s = proj.px(pr.xMax),
        y0s = proj.py(pr.yMax),
        y1s = proj.py(pr.yMin);
      renderSmoothSurface(gDensity, g.vals, g.nx, g.ny, x0s, y0s, x1s - x0s, y1s - y0s, 0.58);

      for (const [x, y, vx, vy] of pr.vec) {
        const x1 = proj.px(x),
          y1 = proj.py(y);
        gField.appendChild(
          svgEl("line", {
            x1: x1.toFixed(1),
            y1: y1.toFixed(1),
            x2: (x1 + vx * 14).toFixed(1),
            y2: (y1 - vy * 14).toFixed(1),
            stroke: "#475569",
            "stroke-width": 1.0,
            opacity: 0.48,
            "marker-end": `url(#aw-ms-arrow-${presetIdx})`,
          })
        );
      }

      const nPts = pr.labels.length;
      ghostLines = [];
      activeLines = [];
      pointCircles = [];

      for (let i = 0; i < nPts; i++) {
        const col = PALETTE[pr.labels[i] % PALETTE.length];
        const fullPts = [];
        for (let k = 0; k < pr.trajs.length; k++) {
          fullPts.push(
            `${proj.px(pr.trajs[k][2 * i]).toFixed(1)},${proj.py(pr.trajs[k][2 * i + 1]).toFixed(1)}`
          );
        }
        const ghost = svgEl("polyline", {
          points: fullPts.join(" "),
          fill: "none",
          stroke: col,
          "stroke-width": 0.9,
          opacity: 0.16,
        });
        gGhostCurves.appendChild(ghost);
        ghostLines.push(ghost);

        const active = svgEl("polyline", {
          points: "",
          fill: "none",
          stroke: col,
          "stroke-width": 1.35,
          opacity: 0.65,
        });
        gActiveCurves.appendChild(active);
        activeLines.push(active);

        const c = svgEl("circle", {
          cx: proj.px(pr.trajs[0][2 * i]).toFixed(1),
          cy: proj.py(pr.trajs[0][2 * i + 1]).toFixed(1),
          r: 3.1,
          fill: col,
          stroke: "#ffffff",
          "stroke-width": 0.75,
          style: "cursor:pointer",
        });
        c.addEventListener("mouseenter", () => {
          selectedIdx = i;
          renderFrame();
        });
        c.addEventListener("click", (ev) => {
          ev.stopPropagation();
          selectedIdx = selectedIdx === i ? -1 : i;
          renderFrame();
        });
        gPoints.appendChild(c);
        pointCircles.push(c);
      }

      svg.onclick = () => {
        if (selectedIdx !== -1) {
          selectedIdx = -1;
          renderFrame();
        }
      };

      for (const [mx, my, lab] of pr.modes) {
        const col = PALETTE[lab % PALETTE.length];
        const px = proj.px(mx),
          py = proj.py(my);
        gModes.appendChild(
          svgEl("circle", {
            cx: px.toFixed(1),
            cy: py.toFixed(1),
            r: 7.2,
            fill: "none",
            stroke: col,
            "stroke-width": 1.6,
            "stroke-dasharray": "3 2",
            opacity: 0.85,
          })
        );
        gModes.appendChild(
          svgEl("circle", {
            cx: px.toFixed(1),
            cy: py.toFixed(1),
            r: 3.6,
            fill: "#0f172a",
            stroke: "#ffffff",
            "stroke-width": 1.3,
          })
        );
      }

      svg.appendChild(gDensity);
      svg.appendChild(gField);
      svg.appendChild(gGhostCurves);
      svg.appendChild(gActiveCurves);
      svg.appendChild(gHighlight);
      svg.appendChild(gPoints);
      svg.appendChild(gModes);
    }

    function renderFrame() {
      const maxT = pr.trajs.length - 1;
      const clamped = Math.max(0, Math.min(maxT, tVal));
      const kFloor = Math.floor(clamped);

      gDensity.style.display = showDensity ? "" : "none";
      gField.style.display = showField ? "" : "none";
      gGhostCurves.style.display = showCurves ? "" : "none";
      gActiveCurves.style.display = showCurves ? "" : "none";

      const nPts = pr.labels.length;
      for (let i = 0; i < nPts; i++) {
        const col = colorBasins ? PALETTE[pr.labels[i] % PALETTE.length] : "#1e293b";
        const [cx, cy] = interpPoint(i, clamped);
        const sx = proj.px(cx),
          sy = proj.py(cy);
        const circ = pointCircles[i];
        circ.setAttribute("cx", sx.toFixed(1));
        circ.setAttribute("cy", sy.toFixed(1));
        circ.setAttribute("fill", col);
        circ.setAttribute("r", i === selectedIdx ? "4.8" : "3.1");

        ghostLines[i].setAttribute("stroke", col);
        if (showCurves) {
          const ptsStr = [];
          for (let k = 0; k <= kFloor; k++) {
            ptsStr.push(
              `${proj.px(pr.trajs[k][2 * i]).toFixed(1)},${proj.py(pr.trajs[k][2 * i + 1]).toFixed(1)}`
            );
          }
          if (clamped > kFloor) ptsStr.push(`${sx.toFixed(1)},${sy.toFixed(1)}`);
          activeLines[i].setAttribute("points", ptsStr.join(" "));
          activeLines[i].setAttribute("stroke", col);
        }
      }

      gHighlight.innerHTML = "";
      if (selectedIdx >= 0 && selectedIdx < nPts) {
        const i = selectedIdx;
        const col = PALETTE[pr.labels[i] % PALETTE.length];
        const ptsStr = [];
        for (let k = 0; k < pr.trajs.length; k++) {
          ptsStr.push(
            `${proj.px(pr.trajs[k][2 * i]).toFixed(1)},${proj.py(pr.trajs[k][2 * i + 1]).toFixed(1)}`
          );
        }
        gHighlight.appendChild(
          svgEl("polyline", {
            points: ptsStr.join(" "),
            fill: "none",
            stroke: "#0f172a",
            "stroke-width": 3.4,
            opacity: 0.9,
          })
        );
        gHighlight.appendChild(
          svgEl("polyline", {
            points: ptsStr.join(" "),
            fill: "none",
            stroke: col,
            "stroke-width": 2.0,
          })
        );
        gHighlight.appendChild(
          svgEl("circle", {
            cx: proj.px(pr.trajs[0][2 * i]).toFixed(1),
            cy: proj.py(pr.trajs[0][2 * i + 1]).toFixed(1),
            r: 4.0,
            fill: "#ffffff",
            stroke: "#0f172a",
            "stroke-width": 1.6,
          })
        );
      }

      tLabel.textContent = `Flow t = ${clamped.toFixed(1)} / ${maxT}`;
      slider.value = String(clamped);

      const resStep = pr.maxStep[Math.min(pr.maxStep.length - 1, Math.round(clamped))];
      const selTxt =
        selectedIdx >= 0
          ? `point #${selectedIdx} → mode ${pr.labels[selectedIdx] + 1}`
          : "hover or click any point to isolate its integral curve";
      statsBar.innerHTML =
        `<span><b>h</b> = ${pr.bw.toFixed(2)}</span>` +
        `<span><b>modes</b> = ${pr.modes.length}</span>` +
        `<span><b>residual step</b> = ${resStep.toFixed(3)}</span>` +
        `<span><b>wasm</b> = ${computeMs.toFixed(1)} ms</span>` +
        `<span class="aw-hint">${selTxt}</span>`;
    }

    function tick(now) {
      if (!playing) return;
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      const maxT = pr.trajs.length - 1;
      tVal += dt * 4.5;
      if (tVal >= maxT) {
        tVal = maxT;
        playing = false;
        playBtn.textContent = "▶ Play";
        playBtn.classList.remove("aw-btn-active");
        renderFrame();
        return;
      }
      renderFrame();
      rafId = requestAnimationFrame(tick);
    }

    recompute();
  }

  /* -------------------------------------------------------------------------
   * 2. Live WASM 2D KDE + 1D Cross-Section Explorer
   * ---------------------------------------------------------------------- */
  function mountKde(host) {
    showLoading(host, "Loading wasm/kernels & wasm/kdtree for live KDE…");
    Promise.all([loadWasm("kernels"), loadWasm("kdtree")])
      .then(([mod, kdMod]) => initKde(host, mod, kdMod))
      .catch((err) => showError(host, err));
  }

  function initKde(host, mod, kdMod) {
    const pts = genKdeMixture(19);
    const nPts = pts.length / 2;
    const bnd = boundsOf(pts, 1.1);
    const nx = 48,
      ny = 36;
    const gx = new Float64Array(nx);
    const gy = new Float64Array(ny);
    for (let i = 0; i < nx; i++) gx[i] = bnd.xMin + ((bnd.xMax - bnd.xMin) * i) / (nx - 1);
    for (let j = 0; j < ny; j++) gy[j] = bnd.yMin + ((bnd.yMax - bnd.yMin) * j) / (ny - 1);
    const gridFlat = new Float64Array(nx * ny * 2);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const idx = j * nx + i;
        gridFlat[2 * idx] = gx[i];
        gridFlat[2 * idx + 1] = gy[j];
      }
    }
    const qtSrc = new mod.QuadTree(pts, null, 12, 20);
    const kdSrc = new kdMod.KdTree(pts, 2, "euclidean", null, 16, "sliding_midpoint");
    const cellArea = ((bnd.xMax - bnd.xMin) / (nx - 1)) * ((bnd.yMax - bnd.yMin) / (ny - 1));

    const kernSpecs = [
      { id: "gaussian", label: "Gaussian", color: "#dc2626", compact: false },
      { id: "epanechnikov", label: "Epanechnikov", color: "#059669", compact: true },
      { id: "uniform", label: "Uniform", color: "#2563eb", compact: true },
      { id: "triangular", label: "Triangular", color: "#0891b2", compact: true },
      { id: "laplace", label: "Laplace", color: "#7c3aed", compact: false },
    ];

    let kernIdx = 0;
    let hVal = 0.85;
    let sliceRow = Math.floor(ny * 0.52);
    let cachedKey = "";
    let cachedGrid = null;

    host.innerHTML = "";
    host.classList.add("aw-card");

    const topBar = el("div", "aw-bar");
    const kernGroup = el("div", "aw-group");
    const kernBtns = kernSpecs.map((k, i) =>
      makeButton(k.label, i === 0, () => {
        kernIdx = i;
        updateBtns();
        render();
      })
    );
    kernBtns.forEach((b) => kernGroup.appendChild(b));
    topBar.appendChild(kernGroup);
    host.appendChild(topBar);

    const svgWrap = el("div", "aw-svg-wrap");
    const svg = svgEl("svg", {
      viewBox: "0 0 680 286",
      width: 680,
      height: 286,
      role: "img",
      "aria-label": "Live WASM 2D kernel density heatmap synchronized with 1D slice profile",
      class: "aw-svg",
    });
    svgWrap.appendChild(svg);
    host.appendChild(svgWrap);

    const sliderBar = el("div", "aw-slider-bar");
    const bwLabel = el("span", "aw-slider-label");
    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "aw-range";
    slider.min = "0.20";
    slider.max = "3.00";
    slider.step = "0.05";
    slider.value = String(hVal);
    slider.addEventListener("input", () => {
      hVal = parseFloat(slider.value);
      render();
    });
    sliderBar.appendChild(bwLabel);
    sliderBar.appendChild(slider);
    host.appendChild(sliderBar);

    const statsBar = el("div", "aw-stats");
    host.appendChild(statsBar);

    const projL = mapProjector(bnd.xMin, bnd.xMax, bnd.yMin, bnd.yMax, 24, 38, 296, 224);

    function evalKernel(kind, d, h) {
      const u = d / h;
      if (kind === "gaussian") return Math.exp(-0.5 * u * u);
      if (kind === "laplace") return Math.exp(-u);
      if (kind === "matern32") {
        const s = Math.sqrt(3) * u;
        return (1 + s) * Math.exp(-s);
      }
      if (kind === "scalar_cauchy") return 1 / (1 + u * u);
      if (u > 1) return 0;
      if (kind === "uniform") return 1;
      if (kind === "triangular") return 1 - u;
      if (kind === "epanechnikov") return 1 - u * u;
      if (kind === "biweight") {
        const t = 1 - u * u;
        return t * t;
      }
      if (kind === "triweight") {
        const t = 1 - u * u;
        return t * t * t;
      }
      if (kind === "tricube") {
        const t = 1 - u * u * u;
        return t * t * t;
      }
      return Math.cos(0.5 * Math.PI * u);
    }

    function computeGrid() {
      const kInfo = kernSpecs[kernIdx];
      const key = `${kInfo.id}:${hVal.toFixed(2)}`;
      if (key === cachedKey && cachedGrid) return cachedGrid;
      const t0 = performance.now();
      let raw;
      if (kInfo.compact) {
        raw = kdSrc.radius_kernel_sum(gridFlat, hVal, kInfo.id, null);
      } else {
        const res = qtSrc.dual_kernel_sum(kInfo.id, 1, 0.35, hVal, gridFlat, false, 4);
        raw = res.values();
        res.free();
      }
      const ms = performance.now() - t0;

      let numSq = 0,
        denSq = 0,
        sumRaw = 0;
      for (let i = 0; i < raw.length; i++) sumRaw += raw[i];
      if (!kInfo.compact) {
        // Exact L2 error on sampled grid points (every 4th cell for sub-ms live check)
        for (let i = 0; i < raw.length; i += 4) {
          const tx = gridFlat[2 * i],
            ty = gridFlat[2 * i + 1];
          let ex = 0;
          for (let j = 0; j < nPts; j++) {
            ex += evalKernel(kInfo.id, Math.hypot(tx - pts[2 * j], ty - pts[2 * j + 1]), hVal);
          }
          const diff = raw[i] - ex;
          numSq += diff * diff;
          denSq += ex * ex;
        }
      }
      const normArea = Math.max(sumRaw * cellArea, 1e-12);
      const vals = new Float64Array(raw.length);
      for (let i = 0; i < raw.length; i++) vals[i] = raw[i] / normArea;
      cachedKey = key;
      cachedGrid = {
        vals,
        err: kInfo.compact ? 0 : Math.sqrt(numSq / Math.max(denSq, 1e-12)),
        ms,
      };
      return cachedGrid;
    }

    function updateBtns() {
      kernBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", i === kernIdx));
    }

    let draggingSlice = false;
    function updateSliceFromEvent(ev) {
      const rect = svg.getBoundingClientRect();
      const svgX = ((ev.clientX - rect.left) / rect.width) * 680;
      const svgY = ((ev.clientY - rect.top) / rect.height) * 286;
      if (svgX < 10 || svgX > 332) return;
      const yWorld = projL.invY(svgY);
      let bestR = 0,
        bestD = Infinity;
      for (let r = 0; r < ny; r++) {
        const d = Math.abs(gy[r] - yWorld);
        if (d < bestD) {
          bestD = d;
          bestR = r;
        }
      }
      if (bestR !== sliceRow) {
        sliceRow = bestR;
        render();
      }
    }

    svg.addEventListener("pointerdown", (ev) => {
      draggingSlice = true;
      updateSliceFromEvent(ev);
    });
    window.addEventListener("pointermove", (ev) => {
      if (draggingSlice) updateSliceFromEvent(ev);
    });
    window.addEventListener("pointerup", () => {
      draggingSlice = false;
    });

    function render() {
      const kInfo = kernSpecs[kernIdx];
      const snap = computeGrid();
      const vals = snap.vals;
      let maxV = 1e-12;
      for (let i = 0; i < vals.length; i++) if (vals[i] > maxV) maxV = vals[i];

      const y0 = gy[sliceRow];
      const y0Px = projL.py(y0);

      svg.innerHTML = "";
      svg.appendChild(
        svgEl("rect", {
          x: 10,
          y: 10,
          width: 322,
          height: 266,
          rx: 7,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );
      const tL = svgEl("text", {
        x: 171,
        y: 28,
        "text-anchor": "middle",
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 11.2,
        "font-weight": 600,
        fill: "#0f172a",
      });
      tL.textContent = kInfo.compact
        ? `2D WASM KdTree density · ${kInfo.label} (h = ${hVal.toFixed(2)})`
        : `2D WASM FMM density · ${kInfo.label} (h = ${hVal.toFixed(2)})`;
      svg.appendChild(tL);

      const x0s = projL.px(bnd.xMin),
        x1s = projL.px(bnd.xMax),
        y0s = projL.py(bnd.yMax),
        y1s = projL.py(bnd.yMin);
      renderSmoothSurface(svg, vals, nx, ny, x0s, y0s, x1s - x0s, y1s - y0s, 0.84);

      const sliceBand = kInfo.compact ? hVal : hVal * 0.85;
      for (let i = 0; i < nPts; i++) {
        const px = pts[2 * i],
          py = pts[2 * i + 1];
        const nearSlice = Math.abs(py - y0) <= sliceBand;
        svg.appendChild(
          svgEl("circle", {
            cx: projL.px(px).toFixed(1),
            cy: projL.py(py).toFixed(1),
            r: nearSlice ? 2.4 : 1.7,
            fill: nearSlice ? "#0f172a" : "#334155",
            opacity: nearSlice ? 0.88 : 0.4,
          })
        );
      }

      svg.appendChild(
        svgEl("line", {
          x1: 22,
          y1: y0Px.toFixed(1),
          x2: 320,
          y2: y0Px.toFixed(1),
          stroke: "#0f172a",
          "stroke-width": 1.6,
          "stroke-dasharray": "5 3",
          style: "cursor:ns-resize",
        })
      );
      svg.appendChild(
        svgEl("rect", {
          x: 24,
          y: (y0Px - 14).toFixed(1),
          width: 58,
          height: 13,
          rx: 3,
          fill: "#0f172a",
          opacity: 0.85,
        })
      );
      const tagTxt = svgEl("text", {
        x: 53,
        y: (y0Px - 4.5).toFixed(1),
        "text-anchor": "middle",
        "font-family": "JetBrains Mono,monospace",
        "font-size": 8.4,
        fill: "#ffffff",
      });
      tagTxt.textContent = `y = ${y0.toFixed(1)}`;
      svg.appendChild(tagTxt);

      // Right panel: 1D cross-section
      svg.appendChild(
        svgEl("rect", {
          x: 348,
          y: 10,
          width: 322,
          height: 266,
          rx: 7,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );
      const tR = svgEl("text", {
        x: 509,
        y: 28,
        "text-anchor": "middle",
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 11.2,
        "font-weight": 600,
        fill: "#0f172a",
      });
      tR.textContent = `Cross-section p̂(x, y₀ = ${y0.toFixed(1)})`;
      svg.appendChild(tR);

      const rx0 = 374,
        rw = 278,
        ryTop = 52,
        ryBot = 248,
        rh = ryBot - ryTop;
      svg.appendChild(
        svgEl("line", {
          x1: rx0,
          y1: ryBot,
          x2: rx0 + rw,
          y2: ryBot,
          stroke: "#94a3b8",
          "stroke-width": 1.1,
        })
      );

      const sliceVals = [];
      let slicePeak = 1e-12;
      for (let ix = 0; ix < nx; ix++) {
        const v = vals[sliceRow * nx + ix];
        sliceVals.push(v);
        if (v > slicePeak) slicePeak = v;
      }
      const yScale = Math.max(maxV, slicePeak);

      const curvePts = [];
      for (let ix = 0; ix < nx; ix++) {
        const px = rx0 + (ix / (nx - 1)) * rw;
        const py = ryBot - (sliceVals[ix] / yScale) * rh;
        curvePts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
      }
      svg.appendChild(
        svgEl("path", {
          d: `M ${rx0},${ryBot} L ${curvePts.join(" L ")} L ${rx0 + rw},${ryBot} Z`,
          fill: kInfo.color,
          opacity: 0.16,
        })
      );
      svg.appendChild(
        svgEl("polyline", {
          points: curvePts.join(" "),
          fill: "none",
          stroke: kInfo.color,
          "stroke-width": 2.4,
        })
      );

      for (let i = 0; i < nPts; i++) {
        if (Math.abs(pts[2 * i + 1] - y0) > sliceBand) continue;
        const px = rx0 + ((pts[2 * i] - bnd.xMin) / (bnd.xMax - bnd.xMin)) * rw;
        svg.appendChild(
          svgEl("line", {
            x1: px.toFixed(1),
            y1: ryBot,
            x2: px.toFixed(1),
            y2: ryBot + 6,
            stroke: "#0f172a",
            "stroke-width": 1.1,
            opacity: 0.65,
          })
        );
      }

      bwLabel.textContent = `Bandwidth h = ${hVal.toFixed(2)}`;
      const accStat = kInfo.compact
        ? `<span><b>KdTree</b> = exact (u ≤ 1)</span>`
        : `<span><b>FMM rel L₂</b> = ${snap.err.toExponential(1)}</span>`;
      statsBar.innerHTML =
        `<span><b>kernel</b> = ${kInfo.label}</span>` +
        accStat +
        `<span><b>wasm</b> = ${snap.ms.toFixed(1)} ms</span>` +
        `<span class="aw-hint">drag or click the left plot to move the y₀ cross-section</span>`;
    }

    updateBtns();
    render();
  }

  /* -------------------------------------------------------------------------
   * 3. Live WASM Geometric t-Spanner Explorer (Stretch + Method + Path)
   * ---------------------------------------------------------------------- */
  function dijkstraPath(n, pts, flatEdges, src, dst) {
    const adj = Array.from({ length: n }, () => []);
    for (let i = 0; i < flatEdges.length; i += 2) {
      const u = flatEdges[i],
        v = flatEdges[i + 1];
      const w = Math.hypot(pts[2 * u] - pts[2 * v], pts[2 * u + 1] - pts[2 * v + 1]);
      adj[u].push([v, w]);
      adj[v].push([u, w]);
    }
    const dist = new Float64Array(n).fill(Infinity);
    const prev = new Int32Array(n).fill(-1);
    const used = new Uint8Array(n);
    dist[src] = 0;
    for (let it = 0; it < n; it++) {
      let u = -1,
        best = Infinity;
      for (let i = 0; i < n; i++) {
        if (!used[i] && dist[i] < best) {
          best = dist[i];
          u = i;
        }
      }
      if (u === -1 || u === dst) break;
      used[u] = 1;
      for (const [v, w] of adj[u]) {
        const nd = dist[u] + w;
        if (nd < dist[v]) {
          dist[v] = nd;
          prev[v] = u;
        }
      }
    }
    const path = [];
    if (isFinite(dist[dst])) {
      for (let cur = dst; cur !== -1; cur = prev[cur]) path.push(cur);
      path.reverse();
    }
    return { dist: dist[dst], path };
  }

  function exactMaxStretch(n, pts, flatEdges) {
    const adj = Array.from({ length: n }, () => []);
    for (let i = 0; i < flatEdges.length; i += 2) {
      const u = flatEdges[i],
        v = flatEdges[i + 1];
      const w = Math.hypot(pts[2 * u] - pts[2 * v], pts[2 * u + 1] - pts[2 * v + 1]);
      adj[u].push([v, w]);
      adj[v].push([u, w]);
    }
    let worst = 1.0,
      wu = 0,
      wv = Math.min(1, n - 1);
    const dist = new Float64Array(n);
    const used = new Uint8Array(n);
    for (let src = 0; src < n; src++) {
      dist.fill(Infinity);
      used.fill(0);
      dist[src] = 0;
      for (let it = 0; it < n; it++) {
        let u = -1,
          best = Infinity;
        for (let i = 0; i < n; i++) {
          if (!used[i] && dist[i] < best) {
            best = dist[i];
            u = i;
          }
        }
        if (u === -1) break;
        used[u] = 1;
        for (const [v, w] of adj[u]) {
          const nd = dist[u] + w;
          if (nd < dist[v]) dist[v] = nd;
        }
      }
      for (let dst = src + 1; dst < n; dst++) {
        const euc = Math.hypot(pts[2 * src] - pts[2 * dst], pts[2 * src + 1] - pts[2 * dst + 1]);
        if (euc > 1e-12) {
          const r = dist[dst] / euc;
          if (r > worst) {
            worst = r;
            wu = src;
            wv = dst;
          }
        }
      }
    }
    return { maxStretch: worst, pair: [wu, wv] };
  }

  function mountSpanner(host) {
    showLoading(host, "Loading wasm/wspd for live geometric spanners…");
    loadWasm("wspd")
      .then((mod) => initSpanner(host, mod))
      .catch((err) => showError(host, err));
  }

  function initSpanner(host, mod) {
    const rawPresets = [
      { name: "Coastal Bay (n=52)", pts: genCoastalBay(52, 9) },
      { name: "Clustered Stations (n=56)", pts: genClusteredStations(56, 9) },
    ];
    const presets = rawPresets.map((p) => {
      const tree = new mod.SplitTree(p.pts, 2, "euclidean", null);
      const wspdTmp = mod.Wspd.from_split_tree(tree, 2.5);
      const emstRes = wspdTmp.mst("bcp");
      const mstEdges = emstRes.edges();
      emstRes.free();
      wspdTmp.free();
      const mstInfo = exactMaxStretch(p.pts.length / 2, p.pts, mstEdges);
      return {
        name: p.name,
        pts: p.pts,
        bnd: boundsOf(p.pts, 0.5),
        tree,
        mstEdges,
        mstMaxStretch: mstInfo.maxStretch,
        defaultPair: mstInfo.pair,
      };
    });

    let presetIdx = 0;
    let method = "greedy";
    let tVal = 2.0;
    let pairA = presets[0].defaultPair[0];
    let pairB = presets[0].defaultPair[1];
    let nextClickIsA = true;
    const graphCache = new Map();

    const methodSpecs = [
      ["greedy", "Greedy (default)"],
      ["pruned", "Pruned WSPD"],
      ["wspd", "Raw WSPD"],
      ["mst", "MST (reference)"],
    ];

    host.innerHTML = "";
    host.classList.add("aw-card");

    const topBar = el("div", "aw-bar");
    const presetGroup = el("div", "aw-group");
    const presetBtns = presets.map((p, i) =>
      makeButton(p.name, i === 0, () => {
        presetIdx = i;
        pairA = presets[i].defaultPair[0];
        pairB = presets[i].defaultPair[1];
        nextClickIsA = true;
        updateBtns();
        render();
      })
    );
    presetBtns.forEach((b) => presetGroup.appendChild(b));
    topBar.appendChild(presetGroup);

    const methGroup = el("div", "aw-group");
    const methBtns = methodSpecs.map(([key, label]) =>
      makeButton(label, key === method, () => {
        method = key;
        updateBtns();
        render();
      })
    );
    methBtns.forEach((b) => methGroup.appendChild(b));
    topBar.appendChild(methGroup);
    host.appendChild(topBar);

    const svgWrap = el("div", "aw-svg-wrap");
    const svg = svgEl("svg", {
      viewBox: "0 0 680 310",
      width: 680,
      height: 310,
      role: "img",
      "aria-label": "Live WASM geometric t-spanner explorer with shortest-path routing",
      class: "aw-svg",
    });
    svgWrap.appendChild(svg);
    host.appendChild(svgWrap);

    const sliderBar = el("div", "aw-slider-bar");
    const tLabel = el("span", "aw-slider-label");
    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "aw-range";
    slider.min = "1.10";
    slider.max = "4.00";
    slider.step = "0.05";
    slider.value = String(tVal);
    slider.addEventListener("input", () => {
      tVal = parseFloat(slider.value);
      render();
    });
    sliderBar.appendChild(tLabel);
    sliderBar.appendChild(slider);
    host.appendChild(sliderBar);

    const statsBar = el("div", "aw-stats");
    host.appendChild(statsBar);

    function activeGraph() {
      const pr = presets[presetIdx];
      if (method === "mst") {
        return { edges: pr.mstEdges, maxStretch: pr.mstMaxStretch, ms: 0 };
      }
      const key = `${presetIdx}:${method}:${tVal.toFixed(2)}`;
      if (graphCache.has(key)) return graphCache.get(key);
      const t0 = performance.now();
      const spRes = pr.tree.spanner(tVal, method);
      const edges = spRes.edges();
      spRes.free();
      const ms = performance.now() - t0;
      const info = exactMaxStretch(pr.pts.length / 2, pr.pts, edges);
      const out = { edges, maxStretch: info.maxStretch, ms };
      graphCache.set(key, out);
      return out;
    }

    function updateBtns() {
      presetBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", i === presetIdx));
      methBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", methodSpecs[i][0] === method));
      slider.disabled = method === "mst";
    }

    function render() {
      const pr = presets[presetIdx];
      const pts = pr.pts;
      const n = pts.length / 2;
      const graph = activeGraph();
      const flatEdges = graph.edges;
      const nEdges = flatEdges.length / 2;

      const proj = mapProjector(pr.bnd.xMin, pr.bnd.xMax, pr.bnd.yMin, pr.bnd.yMax, 28, 22, 624, 266);
      const euc = Math.hypot(
        pts[2 * pairA] - pts[2 * pairB],
        pts[2 * pairA + 1] - pts[2 * pairB + 1]
      );
      const sp = dijkstraPath(n, pts, flatEdges, pairA, pairB);
      const ratio = euc > 1e-12 ? sp.dist / euc : 1.0;

      svg.innerHTML = "";
      svg.appendChild(
        svgEl("rect", {
          x: 10,
          y: 8,
          width: 660,
          height: 294,
          rx: 7,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );

      // Batched edge path
      const dense = nEdges > 350;
      const segs = [];
      for (let i = 0; i < flatEdges.length; i += 2) {
        const u = flatEdges[i],
          v = flatEdges[i + 1];
        segs.push(
          `M${proj.px(pts[2 * u]).toFixed(1)},${proj.py(pts[2 * u + 1]).toFixed(1)}` +
            `L${proj.px(pts[2 * v]).toFixed(1)},${proj.py(pts[2 * v + 1]).toFixed(1)}`
        );
      }
      svg.appendChild(
        svgEl("path", {
          d: segs.join(""),
          fill: "none",
          stroke: dense ? "#94a3b8" : "#64748b",
          "stroke-width": dense ? 0.55 : 1.15,
          opacity: dense ? 0.28 : 0.62,
        })
      );

      svg.appendChild(
        svgEl("line", {
          x1: proj.px(pts[2 * pairA]).toFixed(1),
          y1: proj.py(pts[2 * pairA + 1]).toFixed(1),
          x2: proj.px(pts[2 * pairB]).toFixed(1),
          y2: proj.py(pts[2 * pairB + 1]).toFixed(1),
          stroke: "#2563eb",
          "stroke-width": 1.8,
          "stroke-dasharray": "5 3",
          opacity: 0.85,
        })
      );

      if (sp.path.length >= 2) {
        const poly = sp.path
          .map((i) => `${proj.px(pts[2 * i]).toFixed(1)},${proj.py(pts[2 * i + 1]).toFixed(1)}`)
          .join(" ");
        svg.appendChild(
          svgEl("polyline", {
            points: poly,
            fill: "none",
            stroke: method === "mst" ? "#dc2626" : "#16a34a",
            "stroke-width": 2.9,
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
          })
        );
      }

      const gNodes = svgEl("g");
      for (let i = 0; i < n; i++) {
        const isA = i === pairA,
          isB = i === pairB,
          isEnd = isA || isB;
        const px = proj.px(pts[2 * i]),
          py = proj.py(pts[2 * i + 1]);
        const c = svgEl("circle", {
          cx: px.toFixed(1),
          cy: py.toFixed(1),
          r: isEnd ? 5.2 : 3.2,
          fill: isEnd ? "#dc2626" : "#1e293b",
          stroke: "#ffffff",
          "stroke-width": isEnd ? 1.5 : 0.8,
          style: "cursor:pointer",
        });
        c.addEventListener("click", () => {
          if (i === pairA || i === pairB) return;
          if (nextClickIsA) pairA = i;
          else pairB = i;
          nextClickIsA = !nextClickIsA;
          render();
        });
        gNodes.appendChild(c);
        if (isEnd) {
          const lbl = svgEl("text", {
            x: (px + 7).toFixed(1),
            y: (py - 6).toFixed(1),
            "font-family": "Inter,system-ui,sans-serif",
            "font-size": 10.5,
            "font-weight": 700,
            fill: "#dc2626",
          });
          lbl.textContent = isA ? "A" : "B";
          gNodes.appendChild(lbl);
        }
      }
      svg.appendChild(gNodes);

      const leg = svgEl("g");
      leg.appendChild(
        svgEl("rect", {
          x: 472,
          y: 16,
          width: 190,
          height: 36,
          rx: 5,
          fill: "#ffffff",
          stroke: "#e2e8f0",
          opacity: 0.94,
        })
      );
      leg.appendChild(
        svgEl("line", {
          x1: 482,
          y1: 28,
          x2: 504,
          y2: 28,
          stroke: "#2563eb",
          "stroke-width": 1.8,
          "stroke-dasharray": "4 2",
        })
      );
      const l1 = svgEl("text", {
        x: 510,
        y: 31,
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 9.2,
        fill: "#334155",
      });
      l1.textContent = `Direct d(A, B) = ${euc.toFixed(2)}`;
      leg.appendChild(l1);
      leg.appendChild(
        svgEl("line", {
          x1: 482,
          y1: 43,
          x2: 504,
          y2: 43,
          stroke: method === "mst" ? "#dc2626" : "#16a34a",
          "stroke-width": 2.4,
        })
      );
      const l2 = svgEl("text", {
        x: 510,
        y: 46,
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 9.2,
        fill: "#334155",
      });
      l2.textContent = `Path d_G(A, B) = ${sp.dist.toFixed(2)} (${ratio.toFixed(2)}×)`;
      leg.appendChild(l2);
      svg.appendChild(leg);

      tLabel.textContent = method === "mst" ? "Stretch t = ∞" : `Stretch t = ${tVal.toFixed(2)}`;

      const epn = (nEdges / n).toFixed(2);
      statsBar.innerHTML =
        `<span><b>|E|</b> = ${nEdges.toLocaleString()} (${epn}n)</span>` +
        `<span><b>A↔B detour</b> = ${ratio.toFixed(2)}×</span>` +
        `<span><b>worst stretch</b> = ${graph.maxStretch.toFixed(2)}×</span>` +
        `<span><b>wasm</b> = ${graph.ms.toFixed(1)} ms</span>` +
        `<span class="aw-hint">click any two stations to compare direct vs. routed distance</span>`;
    }

    updateBtns();
    render();
  }

  /* -------------------------------------------------------------------------
   * 4. Live WASM Cluster Tree / Dendrogram + RSL / FOSC Explorer (5 Datasets)
   * ---------------------------------------------------------------------- */
  function mountClusterTree(host) {
    showLoading(host, "Loading wasm/mst for live cluster tree & FOSC…");
    loadWasm("mst")
      .then((mod) => initClusterTree(host, mod))
      .catch((err) => showError(host, err));
  }

  function initClusterTree(host, mod) {
    const datasets = [
      {
        name: "Multi-Density Blobs",
        pts: genMultiDensityBlobs(220, 14),
        minCs: 20,
        rslMinCs: 10,
        hint: "two crescents, one tight blob, and uniform background clutter",
      },
      {
        name: "Varied Density",
        pts: genVariedDensity(200, 33),
        minCs: 14,
        rslMinCs: 9,
        hint: "tight, medium, and diffuse clouds: no single horizontal cut isolates all three",
      },
      {
        name: "Concentric Rings",
        pts: genConcentricRings(200, 0.85, 2.0, 0.09, 27),
        minCs: 16,
        rslMinCs: 10,
        hint: "non-convex nested shells separated cleanly by connectivity",
      },
      {
        name: "Interlocking Moons",
        pts: genTwoMoons(180, 0.22, 11),
        minCs: 14,
        rslMinCs: 9,
        hint: "curved non-convex arcs bridged by noise when k = 1",
      },
      {
        name: "Clusterable Shapes",
        pts: genClusterableShapes(300, 42),
        minCs: 16,
        rslMinCs: 10,
        hint: "arcs, rotated streak, varied-density blobs, and clutter",
      },
      {
        name: "Chameleon DS3",
        pts: genChameleonShapes(340, 51),
        minCs: 16,
        rslMinCs: 10,
        hint: "six non-convex shapes (wave, C-arc, core, bar, blobs) in clutter",
      },
    ].map((d) => ({ ...d, bnd: boundsOf(d.pts, 0.18) }));

    let dsIdx = 0;
    let kVal = 6;
    let mode = "hdbscan";
    let rightView = "condensed";
    let cutFrac = 0.55;
    let cachedKey = "";
    let cachedTree = null;

    const modeSpecs = [
      ["hdbscan", "HDBSCAN (Max Stability)"],
      ["leaf", "Leaf Clusters"],
      ["rsl", "RSL Horizontal Cut"],
    ];
    const viewSpecs = [
      ["condensed", "Condensed Tree"],
      ["dendrogram", "Dendrogram"],
    ];

    host.innerHTML = "";
    host.classList.add("aw-card");

    const dsBar = el("div", "aw-bar");
    const dsGroup = el("div", "aw-group");
    const dsBtns = datasets.map((ds, i) =>
      makeButton(ds.name, i === dsIdx, () => {
        dsIdx = i;
        updateBtns();
        render();
      })
    );
    dsBtns.forEach((b) => dsGroup.appendChild(b));
    dsBar.appendChild(dsGroup);
    host.appendChild(dsBar);

    const topBar = el("div", "aw-bar");
    const modeGroup = el("div", "aw-group");
    const modeBtns = modeSpecs.map(([key, label]) =>
      makeButton(label, key === mode, () => {
        mode = key;
        if (mode === "rsl") rightView = "dendrogram";
        updateBtns();
        render();
      })
    );
    modeBtns.forEach((b) => modeGroup.appendChild(b));
    topBar.appendChild(modeGroup);

    const viewGroup = el("div", "aw-group");
    const viewBtns = viewSpecs.map(([key, label]) =>
      makeButton(label, key === rightView, () => {
        rightView = key;
        updateBtns();
        render();
      })
    );
    viewBtns.forEach((b) => viewGroup.appendChild(b));
    topBar.appendChild(viewGroup);
    host.appendChild(topBar);

    const svgWrap = el("div", "aw-svg-wrap");
    const svg = svgEl("svg", {
      viewBox: "0 0 680 286",
      width: 680,
      height: 286,
      role: "img",
      "aria-label": "Live WASM 2D clusters and cluster tree / condensed tree visualization",
      class: "aw-svg",
    });
    svgWrap.appendChild(svg);
    host.appendChild(svgWrap);

    // Continuous integer k slider (1 .. 24)
    const kBar = el("div", "aw-slider-bar");
    const kLabel = el("span", "aw-slider-label");
    const kSlider = document.createElement("input");
    kSlider.type = "range";
    kSlider.className = "aw-range";
    kSlider.min = "1";
    kSlider.max = "24";
    kSlider.step = "1";
    kSlider.value = String(kVal);
    kSlider.addEventListener("input", () => {
      kVal = parseInt(kSlider.value, 10);
      render();
    });
    kBar.appendChild(kLabel);
    kBar.appendChild(kSlider);
    host.appendChild(kBar);

    // Horizontal RSL cut slider (shown ONLY in RSL Horizontal Cut mode)
    const sliderBar = el("div", "aw-slider-bar");
    const cutLabel = el("span", "aw-slider-label");
    const cutSlider = document.createElement("input");
    cutSlider.type = "range";
    cutSlider.className = "aw-range";
    cutSlider.min = "0.05";
    cutSlider.max = "0.98";
    cutSlider.step = "0.01";
    cutSlider.value = String(cutFrac);
    cutSlider.addEventListener("input", () => {
      cutFrac = parseFloat(cutSlider.value);
      render();
    });
    sliderBar.appendChild(cutLabel);
    sliderBar.appendChild(cutSlider);
    host.appendChild(sliderBar);

    const statsBar = el("div", "aw-stats");
    host.appendChild(statsBar);

    function computeTree() {
      const ds = datasets[dsIdx];
      const key = `${dsIdx}:${kVal}`;
      if (key === cachedKey && cachedTree) return cachedTree;
      const n = ds.pts.length / 2;
      const t0 = performance.now();
      let edges, weights;
      if (kVal === 1) {
        const res = mod.mst(ds.pts, 2, "euclidean", null, "kdtree");
        edges = res.edges();
        weights = res.weights();
        res.free();
      } else {
        const res = mod.mst_mutual_reachability(ds.pts, 2, kVal, "euclidean", null);
        edges = res.edges();
        weights = res.weights();
        res.free();
      }
      const wasmMs = performance.now() - t0;
      const link = mstToLinkage(n, edges, weights);
      const dend = linkageToDendrogram(link);
      const eomRes = condenseAndExtractFosc(link, ds.minCs, "eom");
      const leafRes = condenseAndExtractFosc(link, ds.minCs, "leaf");
      cachedKey = key;
      cachedTree = { link, dend, eomRes, leafRes, wasmMs };
      return cachedTree;
    }

    function updateBtns() {
      dsBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", i === dsIdx));
      modeBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", modeSpecs[i][0] === mode));
      viewBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", viewSpecs[i][0] === rightView));
      sliderBar.style.display = mode === "rsl" ? "" : "none";
    }

    function render() {
      const ds = datasets[dsIdx];
      const n = ds.pts.length / 2;
      const tree = computeTree();
      const rCut = cutFrac * tree.dend.maxH;
      const activeRes = mode === "leaf" ? tree.leafRes : tree.eomRes;
      const labels =
        mode === "rsl" ? cutLinkage(tree.link, rCut, ds.rslMinCs) : activeRes.labels;

      const projL = mapProjector(ds.bnd.xMin, ds.bnd.xMax, ds.bnd.yMin, ds.bnd.yMax, 24, 38, 294, 224);
      svg.innerHTML = "";
      svg.appendChild(
        svgEl("rect", {
          x: 10,
          y: 10,
          width: 322,
          height: 266,
          rx: 7,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );
      const tL = svgEl("text", {
        x: 171,
        y: 28,
        "text-anchor": "middle",
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 11.2,
        "font-weight": 600,
        fill: "#0f172a",
      });
      tL.textContent =
        mode === "rsl"
          ? `RSL cut (k = ${kVal}, r = ${rCut.toFixed(2)})`
          : mode === "hdbscan"
            ? `HDBSCAN Max Stability (k = ${kVal})`
            : `Leaf Clusters (k = ${kVal})`;
      svg.appendChild(tL);

      let nNoise = 0,
        maxLbl = -1;
      for (let i = 0; i < n; i++) {
        if (labels[i] < 0) nNoise++;
        else if (labels[i] > maxLbl) maxLbl = labels[i];
      }
      renderBatchedDots(svg, projL, ds.pts, n, labels, n > 260 ? 2.5 : 3.0);

      if (rightView === "condensed") {
        renderCondensedTreePanel(
          svg,
          348,
          10,
          322,
          266,
          `Condensed tree (m_min = ${ds.minCs})`,
          activeRes.nodes,
          mode === "rsl" ? [] : activeRes.selectedList
        );
      } else {
        renderBatchedDendrogram(
          svg,
          348,
          10,
          322,
          266,
          kVal === 1 ? "Single-linkage tree (k = 1)" : `Cluster tree (k = ${kVal})`,
          tree.link,
          tree.dend,
          labels,
          mode === "rsl" ? rCut : null,
          mode === "rsl"
            ? `r = ${rCut.toFixed(2)} (λ = ${(1 / Math.max(rCut, 1e-6)).toFixed(1)})`
            : null
        );
      }

      kLabel.textContent = `Core k = ${kVal}`;
      cutLabel.textContent = `Cut r = ${rCut.toFixed(2)}`;

      statsBar.innerHTML =
        `<span><b>k</b> = ${kVal}</span>` +
        `<span><b>clusters</b> = ${maxLbl + 1}</span>` +
        `<span><b>noise</b> = ${nNoise}</span>` +
        `<span><b>wasm/mst</b> = ${tree.wasmMs.toFixed(1)} ms</span>` +
        `<span class="aw-hint">${ds.hint}</span>`;
    }

    updateBtns();
    render();
  }

  /* -------------------------------------------------------------------------
   * 5. Live WASM Sampling Convergence Animation: RSL vs. SL (n = 32 .. 1536)
   *    Colors points and dendrogram leaves by TRUE high-density clusters A, A'
   *    and plots empirical k-NN density merge heights λ̂_n against true λ*.
   * ---------------------------------------------------------------------- */
  function mountRslConvergence(host) {
    showLoading(host, "Loading wasm/mst for live sampling convergence (up to n = 1,536)…");
    loadWasm("mst")
      .then((mod) => initRslConvergence(host, mod))
      .catch((err) => showError(host, err));
  }

  function initRslConvergence(host, mod) {
    const N_MIN = 32;
    const N_MAX = 1536;
    const N_STEP = 16;

    // 2D nested distribution: overlapping bivariate normals + 8% uniform background clutter
    // Chosen in the moderate-contrast regime where 2D single linkage chains as n grows while RSL converges!
    const sep2 = 2.95;
    const std2 = 0.84;
    const clutter2 = 0.08;
    const sliceFrac2 = 0.4;
    const delta2 = sep2 / (2.0 * Math.SQRT2);
    const mu1_2d = [-delta2, delta2];
    const mu2_2d = [delta2, -delta2];
    const inv2s2_2d = 0.5 / (std2 * std2);
    const norm2_2d = (0.5 * (1.0 - clutter2)) / (2.0 * Math.PI * std2 * std2);
    const bg2 = clutter2 / (6.4 * 6.4);
    const evalP2d = (x, y) =>
      bg2 +
      norm2_2d *
        (Math.exp(-inv2s2_2d * ((x - mu1_2d[0]) ** 2 + (y - mu1_2d[1]) ** 2)) +
          Math.exp(-inv2s2_2d * ((x - mu2_2d[0]) ** 2 + (y - mu2_2d[1]) ** 2)));
    const pSad2d = evalP2d(0, 0);
    const pMax2d = evalP2d(mu1_2d[0], mu1_2d[1]);
    const slice2d = pSad2d + sliceFrac2 * (pMax2d - pSad2d);

    const pts2d = genBivariateNormals(N_MAX, sep2, std2, clutter2, 17);
    const contours2d = buildBivariateContours(sep2, std2, clutter2, -3.6, 3.6, -3.6, 3.6, sliceFrac2);
    // Exact ground-truth high-density clusters A (1 = blue) and A' (2 = red) of L_p(slice2d)
    const core2d = new Uint8Array(N_MAX);
    const trueLbl2d = new Int32Array(N_MAX).fill(-1);
    for (let i = 0; i < N_MAX; i++) {
      const x = pts2d[2 * i],
        y = pts2d[2 * i + 1];
      if (evalP2d(x, y) >= slice2d) {
        const isRight = x - y > 0;
        core2d[i] = isRight ? 2 : 1;
        trueLbl2d[i] = isRight ? 1 : 0;
      }
    }

    // 1D nested bimodal density: valley minimum at x* = 0
    const mu1d = 1.65;
    const std1d = 0.78;
    const norm1 = 0.5 / (Math.sqrt(2.0 * Math.PI) * std1d);
    const evalP1d = (x) =>
      norm1 *
      (Math.exp(-0.5 * ((x + mu1d) / std1d) ** 2) + Math.exp(-0.5 * ((x - mu1d) / std1d) ** 2));
    const pSad1d = evalP1d(0);
    const pMax1d = evalP1d(mu1d);
    const slice1d = pSad1d + 0.36 * (pMax1d - pSad1d);

    const { xs: xs1d, jitter: jit1d } = genBimodal1D(N_MAX, mu1d, std1d, 19);
    const core1d = new Uint8Array(N_MAX);
    for (let i = 0; i < N_MAX; i++) {
      if (evalP1d(xs1d[i]) >= slice1d) {
        core1d[i] = xs1d[i] < 0 ? 1 : 2;
      }
    }
    const curve1d = [];
    for (let i = 0; i <= 140; i++) {
      const x = -4.2 + (8.4 * i) / 140;
      curve1d.push([x, evalP1d(x)]);
    }

    let dim = "2d";
    let method = "rsl";
    let nCur = 128;
    let playing = false;
    let rafId = 0;
    let lastTick = 0;
    const cache = new Map();

    host.innerHTML = "";
    host.classList.add("aw-card");

    const topBar = el("div", "aw-bar");
    const dimGroup = el("div", "aw-group");
    const dimSpecs = [
      ["2d", "2D Bivariate Mixture"],
      ["1d", "1D Bimodal Density"],
    ];
    const dimBtns = dimSpecs.map(([key, label]) =>
      makeButton(label, key === dim, () => {
        dim = key;
        stopPlay();
        updateBtns();
        seedAnchors();
        render();
      })
    );
    dimBtns.forEach((b) => dimGroup.appendChild(b));
    topBar.appendChild(dimGroup);

    const methGroup = el("div", "aw-group");
    const methSpecs = [
      ["rsl", "RSL (k ∝ √n)"],
      ["sl", "Single Linkage (k = 1)"],
    ];
    const methBtns = methSpecs.map(([key, label]) =>
      makeButton(label, key === method, () => {
        method = key;
        updateBtns();
        seedAnchors();
        render();
      })
    );
    methBtns.forEach((b) => methGroup.appendChild(b));
    topBar.appendChild(methGroup);

    const playGroup = el("div", "aw-group");
    const playBtn = makeButton("▶ Play", false, () => {
      if (playing) {
        stopPlay();
      } else {
        if (nCur >= N_MAX) nCur = N_MIN;
        playing = true;
        playBtn.textContent = "❚❚ Pause";
        playBtn.classList.add("aw-btn-active");
        lastTick = performance.now();
        rafId = requestAnimationFrame(stepAnim);
      }
    });
    const resetBtn = makeButton("↺ Reset", false, () => {
      stopPlay();
      nCur = N_MIN;
      nSlider.value = String(nCur);
      render();
    });
    playGroup.appendChild(playBtn);
    playGroup.appendChild(resetBtn);
    topBar.appendChild(playGroup);
    host.appendChild(topBar);

    const svgWrap = el("div", "aw-svg-wrap");
    const svg = svgEl("svg", {
      viewBox: "0 0 680 404",
      width: 680,
      height: 404,
      role: "img",
      "aria-label":
        "Live WASM cluster-tree convergence of RSL and single linkage colored by true high-density clusters A and A prime",
      class: "aw-svg",
    });
    svgWrap.appendChild(svg);
    host.appendChild(svgWrap);

    const sliderBar = el("div", "aw-slider-bar");
    const nLabel = el("span", "aw-slider-label");
    const nSlider = document.createElement("input");
    nSlider.type = "range";
    nSlider.className = "aw-range";
    nSlider.min = String(N_MIN);
    nSlider.max = String(N_MAX);
    nSlider.step = String(N_STEP);
    nSlider.value = String(nCur);
    nSlider.addEventListener("input", () => {
      stopPlay();
      nCur = parseInt(nSlider.value, 10);
      render();
    });
    sliderBar.appendChild(nLabel);
    sliderBar.appendChild(nSlider);
    host.appendChild(sliderBar);

    const statsBar = el("div", "aw-stats");
    host.appendChild(statsBar);

    function stopPlay() {
      playing = false;
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      playBtn.textContent = "▶ Play";
      playBtn.classList.remove("aw-btn-active");
    }

    function stepAnim(now) {
      if (!playing) return;
      if (now - lastTick >= 45) {
        lastTick = now;
        nCur = Math.min(N_MAX, nCur + N_STEP);
        nSlider.value = String(nCur);
        render();
        if (nCur >= N_MAX) {
          stopPlay();
          return;
        }
      }
      rafId = requestAnimationFrame(stepAnim);
    }

    function updateBtns() {
      dimBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", dimSpecs[i][0] === dim));
      methBtns.forEach((b, i) => b.classList.toggle("aw-btn-active", methSpecs[i][0] === method));
    }

    function runFrameAt(dKey, mKey, nVal) {
      const cKey = `${dKey}:${mKey}:${nVal}`;
      if (cache.has(cKey)) return cache.get(cKey);
      const is2d = dKey === "2d";
      const d = is2d ? 2 : 1;
      // k ~ sqrt(n) satisfies k / log(n) -> inf and k / n -> 0 (Eldridge-Belkin-Wang merge distortion)
      const kVal = mKey === "sl" ? 1 : Math.max(4, Math.round((is2d ? 1.45 : 1.75) * Math.sqrt(nVal)));
      const subFlat = is2d ? pts2d.subarray(0, nVal * 2) : xs1d.subarray(0, nVal);

      const t0 = performance.now();
      let edges, weights;
      if (kVal === 1) {
        const res = mod.mst(subFlat, d, "euclidean", null, "kdtree");
        edges = res.edges();
        weights = res.weights();
        res.free();
      } else {
        const res = mod.mst_mutual_reachability(subFlat, d, kVal, "euclidean", null);
        edges = res.edges();
        weights = res.weights();
        res.free();
      }
      const wasmMs = performance.now() - t0;
      const link = mstToLinkage(nVal, edges, weights);
      const dend = linkageToDendrogram(link);
      const analysis = analyzeHartiganAndMerge(
        nVal,
        d,
        kVal,
        link,
        is2d ? core2d : core1d
      );
      const trueSad = is2d ? pSad2d : pSad1d;
      const mergeErr = Math.abs(analysis.mergeLambda - trueSad);
      const out = { n: nVal, kVal, link, dend, analysis, mergeErr, wasmMs };
      cache.set(cKey, out);
      return out;
    }

    function seedAnchors() {
      for (const anchor of [32, 80, 160, 288, 448, 672, 960, 1248, 1536]) {
        runFrameAt(dim, method, anchor);
      }
    }

    function renderMiniConvChart(x0, y0, w, h, title, ptsArr, yMin, yMax, refY, refLbl, color, fmt) {
      svg.appendChild(
        svgEl("rect", {
          x: x0,
          y: y0,
          width: w,
          height: h,
          rx: 6,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );
      const t = svgEl("text", {
        x: x0 + 10,
        y: y0 + 15,
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 9.8,
        "font-weight": 600,
        fill: "#0f172a",
      });
      t.textContent = title;
      svg.appendChild(t);

      const px0 = x0 + 38,
        pw = w - 50,
        pyTop = y0 + 23,
        pyBot = y0 + h - 18,
        ph = pyBot - pyTop;
      const mx = (nv) => px0 + ((nv - N_MIN) / (N_MAX - N_MIN)) * pw;
      const my = (yv) =>
        pyBot - Math.max(0, Math.min(1, (yv - yMin) / Math.max(yMax - yMin, 1e-9))) * ph;

      // Clean L-axes (zero interior gridlines)
      svg.appendChild(
        svgEl("line", { x1: px0, y1: pyTop, x2: px0, y2: pyBot, stroke: "#cbd5e1", "stroke-width": 1.0 })
      );
      svg.appendChild(
        svgEl("line", { x1: px0, y1: pyBot, x2: px0 + pw, y2: pyBot, stroke: "#cbd5e1", "stroke-width": 1.0 })
      );
      for (const frac of [0, 1]) {
        const yv = yMin + frac * (yMax - yMin);
        const yl = svgEl("text", {
          x: px0 - 5,
          y: (my(yv) + 3).toFixed(1),
          "text-anchor": "end",
          "font-family": "JetBrains Mono,monospace",
          "font-size": 7.8,
          fill: "#64748b",
        });
        yl.textContent = fmt(yv);
        svg.appendChild(yl);
      }

      if (refY !== null) {
        const ry = my(refY);
        svg.appendChild(
          svgEl("line", {
            x1: px0,
            y1: ry.toFixed(1),
            x2: px0 + pw,
            y2: ry.toFixed(1),
            stroke: "#d97706",
            "stroke-width": 1.25,
            "stroke-dasharray": "4 3",
          })
        );
        if (refLbl) {
          const rl = svgEl("text", {
            x: px0 + pw,
            y: Math.max(pyTop + 8, ry - 3).toFixed(1),
            "text-anchor": "end",
            "font-family": "JetBrains Mono,monospace",
            "font-size": 7.8,
            "font-weight": 700,
            fill: "#b45309",
          });
          rl.textContent = refLbl;
          svg.appendChild(rl);
        }
      }

      const poly = ptsArr.map((p) => `${mx(p.n).toFixed(1)},${my(p.y).toFixed(1)}`).join(" ");
      svg.appendChild(
        svgEl("polyline", {
          points: poly,
          fill: "none",
          stroke: color,
          "stroke-width": 1.7,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        })
      );

      // Show Hartigan status dots along the sampled curve (green = disjoint, red = chained)
      for (const p of ptsArr) {
        if (p.hart === undefined) continue;
        svg.appendChild(
          svgEl("circle", {
            cx: mx(p.n).toFixed(1),
            cy: my(p.y).toFixed(1),
            r: p.n === nCur ? 4.1 : 2.3,
            fill: p.hart ? "#16a34a" : "#dc2626",
            stroke: "#ffffff",
            "stroke-width": p.n === nCur ? 1.3 : 0.7,
          })
        );
      }

      const curX = mx(nCur);
      svg.appendChild(
        svgEl("line", {
          x1: curX.toFixed(1),
          y1: pyTop - 1,
          x2: curX.toFixed(1),
          y2: pyBot + 1,
          stroke: "#0f172a",
          "stroke-width": 1.0,
          "stroke-dasharray": "2 2",
          opacity: 0.55,
        })
      );
      const curPt = ptsArr.find((p) => p.n === nCur);
      if (curPt && curPt.hart === undefined) {
        svg.appendChild(
          svgEl("circle", {
            cx: mx(curPt.n).toFixed(1),
            cy: my(curPt.y).toFixed(1),
            r: 4.0,
            fill: color,
            stroke: "#ffffff",
            "stroke-width": 1.3,
          })
        );
      }

      for (const nv of [N_MIN, N_MAX]) {
        const xl = svgEl("text", {
          x: mx(nv).toFixed(1),
          y: pyBot + 12,
          "text-anchor": nv === N_MIN ? "start" : "end",
          "font-family": "JetBrains Mono,monospace",
          "font-size": 7.8,
          fill: "#64748b",
        });
        xl.textContent = `n=${nv}`;
        svg.appendChild(xl);
      }
    }

    function render() {
      const f = runFrameAt(dim, method, nCur);
      const is2d = dim === "2d";
      const trueSad = is2d ? pSad2d : pSad1d;
      const trueMax = is2d ? pMax2d : pMax1d;
      const trueSlice = is2d ? slice2d : slice1d;
      const treeMaxDens = trueMax * 1.24;

      svg.innerHTML = "";

      if (is2d) {
        const proj = mapProjector(-3.6, 3.6, -3.6, 3.6, 22, 36, 298, 236);
        svg.appendChild(
          svgEl("rect", {
            x: 10,
            y: 10,
            width: 322,
            height: 274,
            rx: 7,
            fill: "#f8fafc",
            stroke: "#e2e8f0",
          })
        );
        const tL = svgEl("text", {
          x: 171,
          y: 28,
          "text-anchor": "middle",
          "font-family": "Inter,system-ui,sans-serif",
          "font-size": 10.8,
          "font-weight": 600,
          fill: "#0f172a",
        });
        tL.textContent = `True level-set clusters A, A′ (n = ${nCur.toLocaleString()})`;
        svg.appendChild(tL);

        // Exact analytical contours: amber = L_p(λ*), blue/red = L_p(λ₀) = A ⊔ A'
        for (const ring of contours2d) {
          const segs = ring.segs;
          if (ring.slice) {
            const segA = [],
              segB = [];
            for (let i = 0; i < segs.length; i += 4) {
              const mx0 = 0.5 * (segs[i] + segs[i + 2]);
              const my0 = 0.5 * (segs[i + 1] + segs[i + 3]);
              const cmd =
                `M${proj.px(segs[i]).toFixed(1)},${proj.py(segs[i + 1]).toFixed(1)}` +
                `L${proj.px(segs[i + 2]).toFixed(1)},${proj.py(segs[i + 3]).toFixed(1)}`;
              if (mx0 - my0 > 0) segB.push(cmd);
              else segA.push(cmd);
            }
            if (segA.length) {
              svg.appendChild(
                svgEl("path", { d: segA.join(""), fill: "none", stroke: "#2563eb", "stroke-width": 1.65, opacity: 0.85 })
              );
            }
            if (segB.length) {
              svg.appendChild(
                svgEl("path", { d: segB.join(""), fill: "none", stroke: "#dc2626", "stroke-width": 1.65, opacity: 0.85 })
              );
            }
          } else {
            const parts = [];
            for (let i = 0; i < segs.length; i += 4) {
              parts.push(
                `M${proj.px(segs[i]).toFixed(1)},${proj.py(segs[i + 1]).toFixed(1)}` +
                  `L${proj.px(segs[i + 2]).toFixed(1)},${proj.py(segs[i + 3]).toFixed(1)}`
              );
            }
            svg.appendChild(
              svgEl("path", {
                d: parts.join(""),
                fill: "none",
                stroke: ring.saddle ? "#d97706" : "#94a3b8",
                "stroke-width": ring.saddle ? 1.35 : 0.75,
                "stroke-dasharray": ring.saddle ? "3 2" : "none",
                opacity: ring.saddle ? 0.86 : 0.35,
              })
            );
          }
        }

        // Sample points colored strictly by TRUE high-density membership (A = blue, A' = red, else gray)
        const rad = nCur > 900 ? 1.5 : nCur > 400 ? 1.85 : nCur > 140 ? 2.25 : 2.8;
        renderBatchedDots(svg, proj, pts2d, nCur, trueLbl2d, rad);

        // Label true clusters A, A' and saddle x*
        for (const [mp, txt, col] of [
          [mu1_2d, "A", "#1d4ed8"],
          [mu2_2d, "A′", "#b91c1c"],
        ]) {
          const lx = proj.px(mp[0]),
            ly = proj.py(mp[1]);
          const tag = svgEl("text", {
            x: lx.toFixed(1),
            y: (ly + 3.5).toFixed(1),
            "text-anchor": "middle",
            "font-family": "Inter,system-ui,sans-serif",
            "font-size": 11.5,
            "font-weight": 800,
            fill: col,
            stroke: "#ffffff",
            "stroke-width": 3.0,
            "paint-order": "stroke",
          });
          tag.textContent = txt;
          svg.appendChild(tag);
        }
        const sx = proj.px(0),
          sy = proj.py(0);
        svg.appendChild(
          svgEl("path", {
            d: `M${(sx - 3.8).toFixed(1)},${(sy - 3.8).toFixed(1)}L${(sx + 3.8).toFixed(1)},${(sy + 3.8).toFixed(1)}M${(sx + 3.8).toFixed(1)},${(sy - 3.8).toFixed(1)}L${(sx - 3.8).toFixed(1)},${(sy + 3.8).toFixed(1)}`,
            stroke: "#b45309",
            "stroke-width": 1.8,
            "stroke-linecap": "round",
          })
        );
      } else {
        // 1D panel sharing the EXACT same vertical density axis [0, treeMaxDens] as the right tree!
        svg.appendChild(
          svgEl("rect", {
            x: 10,
            y: 10,
            width: 322,
            height: 274,
            rx: 7,
            fill: "#f8fafc",
            stroke: "#e2e8f0",
          })
        );
        const tL = svgEl("text", {
          x: 171,
          y: 28,
          "text-anchor": "middle",
          "font-family": "Inter,system-ui,sans-serif",
          "font-size": 10.8,
          "font-weight": 600,
          fill: "#0f172a",
        });
        tL.textContent = `1D density p(x) & true A, A′ (n = ${nCur.toLocaleString()})`;
        svg.appendChild(tL);

        const x0 = 38,
          w = 280,
          yTop = 44,
          yBot = 254,
          hPlot = yBot - yTop;
        const mx = (xv) => x0 + ((xv + 4.2) / 8.4) * w;
        const my = (pv) => yBot - Math.min(1.0, pv / treeMaxDens) * hPlot;

        // Clean L-axes
        svg.appendChild(
          svgEl("line", { x1: x0, y1: yTop, x2: x0, y2: yBot, stroke: "#cbd5e1", "stroke-width": 1.0 })
        );
        svg.appendChild(
          svgEl("line", { x1: x0, y1: yBot, x2: x0 + w, y2: yBot, stroke: "#cbd5e1", "stroke-width": 1.0 })
        );

        // Base density curve
        const cPts = curve1d.map((pt) => `${mx(pt[0]).toFixed(1)},${my(pt[1]).toFixed(1)}`);
        svg.appendChild(
          svgEl("polygon", {
            points: `${mx(-4.2).toFixed(1)},${yBot} ${cPts.join(" ")} ${mx(4.2).toFixed(1)},${yBot}`,
            fill: "#cbd5e1",
            opacity: 0.36,
          })
        );
        svg.appendChild(
          svgEl("polyline", { points: cPts.join(" "), fill: "none", stroke: "#334155", "stroke-width": 1.6 })
        );

        // Shaded true high-density caps A (blue) and A' (red) above slice1d
        for (const [sign, col, lbl] of [
          [-1, "#2563eb", "A"],
          [1, "#dc2626", "A′"],
        ]) {
          const cap = curve1d.filter(([xv, pv]) => xv * sign > 0 && pv >= slice1d);
          if (cap.length >= 2) {
            const yLv = my(slice1d);
            const ptsStr =
              `${mx(cap[0][0]).toFixed(1)},${yLv.toFixed(1)} ` +
              cap.map(([xv, pv]) => `${mx(xv).toFixed(1)},${my(pv).toFixed(1)}`).join(" ") +
              ` ${mx(cap[cap.length - 1][0]).toFixed(1)},${yLv.toFixed(1)}`;
            svg.appendChild(svgEl("polygon", { points: ptsStr, fill: col, "fill-opacity": 0.24 }));
            const capTag = svgEl("text", {
              x: mx(sign * mu1d).toFixed(1),
              y: (my(pMax1d) - 6).toFixed(1),
              "text-anchor": "middle",
              "font-family": "Inter,system-ui,sans-serif",
              "font-size": 10.5,
              "font-weight": 700,
              fill: col,
            });
            capTag.textContent = lbl;
            svg.appendChild(capTag);
          }
        }

        // Steady horizontal reference lines: true saddle λ* (amber) and slice λ₀ (dotted)
        svg.appendChild(
          svgEl("line", {
            x1: x0,
            y1: my(slice1d).toFixed(1),
            x2: x0 + w,
            y2: my(slice1d).toFixed(1),
            stroke: "#64748b",
            "stroke-width": 0.9,
            "stroke-dasharray": "2 3",
            opacity: 0.65,
          })
        );
        svg.appendChild(
          svgEl("line", {
            x1: x0,
            y1: my(pSad1d).toFixed(1),
            x2: x0 + w,
            y2: my(pSad1d).toFixed(1),
            stroke: "#d97706",
            "stroke-width": 1.35,
            "stroke-dasharray": "4 3",
            opacity: 0.9,
          })
        );
        // Empirical merge height λ̂_n(A, A') aligned horizontally onto the density panel
        if (f.analysis.lcaAB >= nCur) {
          svg.appendChild(
            svgEl("line", {
              x1: x0,
              y1: my(f.analysis.mergeLambda).toFixed(1),
              x2: x0 + w,
              y2: my(f.analysis.mergeLambda).toFixed(1),
              stroke: "#0f172a",
              "stroke-width": 1.1,
              "stroke-dasharray": "2 2",
              opacity: 0.68,
            })
          );
        }

        // Ground-truth colored 1D rug of samples along the bottom strip (yBot + 4..20)
        const rugA = [],
          rugB = [],
          rugG = [];
        for (let i = 0; i < nCur; i++) {
          const cmd = `M${mx(xs1d[i]).toFixed(1)},${(yBot + 5 + jit1d[i] * 14).toFixed(1)}h0.01`;
          if (core1d[i] === 1) rugA.push(cmd);
          else if (core1d[i] === 2) rugB.push(cmd);
          else rugG.push(cmd);
        }
        const dotW = nCur > 700 ? 2.4 : nCur > 300 ? 3.0 : 3.8;
        for (const [arr, col, op] of [
          [rugG, "#94a3b8", 0.45],
          [rugA, "#2563eb", 0.88],
          [rugB, "#dc2626", 0.88],
        ]) {
          if (arr.length) {
            svg.appendChild(
              svgEl("path", {
                d: arr.join(""),
                fill: "none",
                stroke: col,
                "stroke-width": dotW,
                "stroke-linecap": "round",
                opacity: op,
              })
            );
          }
        }
      }

      // Right panel: density-aligned cluster tree with ground-truth colored leaves & A_n / A'_n brackets
      renderDensityAlignedTree(
        svg,
        348,
        10,
        322,
        274,
        method === "rsl"
          ? `RSL density tree (k = ${f.kVal})`
          : "Single-linkage density tree (k = 1)",
        f.link,
        f.dend,
        is2d ? core2d : core1d,
        f.analysis,
        treeMaxDens,
        trueSad,
        trueSlice
      );

      // Bottom convergence strip: merge height λ̂_n vs. true λ* + error |λ̂_n − λ*| & Hartigan status
      const prefix = `${dim}:${method}:`;
      const series = [];
      for (const [k, val] of cache.entries()) {
        if (k.startsWith(prefix)) series.push(val);
      }
      series.sort((a, b) => a.n - b.n);

      const lamPts = series.map((s) => ({
        n: s.n,
        y: Math.min(s.analysis.mergeLambda, treeMaxDens),
        hart: s.analysis.hartiganDisjoint,
      }));
      const errPts = series.map((s) => ({
        n: s.n,
        y: Math.min(s.mergeErr, trueMax),
        hart: s.analysis.hartiganDisjoint,
      }));
      const maxErrY = Math.max(trueSad * 1.4, Math.min(trueMax, Math.max(...errPts.map((p) => p.y)) * 1.15));

      renderMiniConvChart(
        10,
        294,
        322,
        100,
        "Empirical merge height λ̂ₙ(A, A′) vs. true saddle λ*",
        lamPts,
        0,
        Math.min(treeMaxDens, Math.max(trueSad * 2.6, Math.max(...lamPts.map((p) => p.y)) * 1.1)),
        trueSad,
        `λ* = ${trueSad.toFixed(3)}`,
        "#2563eb",
        (v) => v.toFixed(2)
      );
      renderMiniConvChart(
        348,
        294,
        322,
        100,
        "Saddle height error |λ̂ₙ − λ*|  (green = Aₙ∩A′ₙ=∅, red = chained)",
        errPts,
        0,
        maxErrY,
        0,
        null,
        "#64748b",
        (v) => v.toFixed(2)
      );

      nLabel.textContent = `Sample n = ${nCur}`;
      const hartBadge = f.analysis.hartiganDisjoint
        ? '<b style="color:#15803d">✓ disjoint (Aₙ ∩ A′ₙ = ∅)</b>'
        : '<b style="color:#dc2626">✗ overlapping (chained)</b>';
      statsBar.innerHTML =
        `<span><b>k</b> = ${f.kVal}</span>` +
        `<span><b>Hartigan</b>: ${hartBadge}</span>` +
        `<span><b>λ̂ₙ(A, A′)</b> = ${f.analysis.mergeLambda.toFixed(3)} (true λ* = ${trueSad.toFixed(3)})</span>` +
        `<span><b>|λ̂ₙ − λ*|</b> = ${f.mergeErr.toFixed(3)}</span>` +
        `<span><b>wasm/mst</b> = ${f.wasmMs.toFixed(1)} ms</span>`;
    }

    updateBtns();
    seedAnchors();
    render();
  }

  /* -------------------------------------------------------------------------
   * 6. Live WASM Mean-Shift Sampling Convergence Animation (n = 24 .. 1024)
   * ---------------------------------------------------------------------- */
  function mountMsConvergence(host) {
    showLoading(host, "Loading wasm/kernels for live Mean-Shift convergence (n → 1,024)…");
    loadWasm("kernels")
      .then((mod) => initMsConvergence(host, mod))
      .catch((err) => showError(host, err));
  }

  function initMsConvergence(host, mod) {
    const N_MIN = 24;
    const N_MAX = 1024;
    const N_STEP = 16;
    const sep = 3.4,
      std = 0.88;
    const delta = sep / (2.0 * Math.SQRT2);
    const mu1 = [-delta, delta];
    const mu2 = [delta, -delta];
    const ptsAll = genBivariateNormals(N_MAX, sep, std, 0.0, 21);
    const contours = buildBivariateContours(sep, std, 0.0, -3.6, 3.6, -3.6, 3.6);

    let nCur = 40;
    let playing = false;
    let rafId = 0;
    let lastTick = 0;
    let showContours = true;
    let showSep = true;
    let showRays = false;
    const curveCache = new Map();

    host.innerHTML = "";
    host.classList.add("aw-card");

    const topBar = el("div", "aw-bar");
    const playGroup = el("div", "aw-group");
    const playBtn = makeButton("▶ Play", false, () => {
      if (playing) {
        stopPlay();
      } else {
        if (nCur >= N_MAX) nCur = N_MIN;
        playing = true;
        playBtn.textContent = "❚❚ Pause";
        playBtn.classList.add("aw-btn-active");
        lastTick = performance.now();
        rafId = requestAnimationFrame(stepAnim);
      }
    });
    const resetBtn = makeButton("↺ Reset", false, () => {
      stopPlay();
      nCur = N_MIN;
      nSlider.value = String(nCur);
      render();
    });
    playGroup.appendChild(playBtn);
    playGroup.appendChild(resetBtn);
    topBar.appendChild(playGroup);

    const toggleGroup = el("div", "aw-group");
    toggleGroup.appendChild(
      makeToggle("True contours", showContours, (v) => {
        showContours = v;
        render();
      })
    );
    toggleGroup.appendChild(
      makeToggle("Valley boundary", showSep, (v) => {
        showSep = v;
        render();
      })
    );
    toggleGroup.appendChild(
      makeToggle("Mode rays", showRays, (v) => {
        showRays = v;
        render();
      })
    );
    topBar.appendChild(toggleGroup);
    host.appendChild(topBar);

    const svgWrap = el("div", "aw-svg-wrap");
    const svg = svgEl("svg", {
      viewBox: "0 0 680 294",
      width: 680,
      height: 294,
      role: "img",
      "aria-label": "Live WASM mean-shift mode and saddle-basin convergence up to n = 1024",
      class: "aw-svg",
    });
    svgWrap.appendChild(svg);
    host.appendChild(svgWrap);

    const sliderBar = el("div", "aw-slider-bar");
    const nLabel = el("span", "aw-slider-label");
    const nSlider = document.createElement("input");
    nSlider.type = "range";
    nSlider.className = "aw-range";
    nSlider.min = String(N_MIN);
    nSlider.max = String(N_MAX);
    nSlider.step = String(N_STEP);
    nSlider.value = String(nCur);
    nSlider.addEventListener("input", () => {
      stopPlay();
      nCur = parseInt(nSlider.value, 10);
      render();
    });
    sliderBar.appendChild(nLabel);
    sliderBar.appendChild(nSlider);
    host.appendChild(sliderBar);

    const statsBar = el("div", "aw-stats");
    host.appendChild(statsBar);

    function stopPlay() {
      playing = false;
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      playBtn.textContent = "▶ Play";
      playBtn.classList.remove("aw-btn-active");
    }

    function stepAnim(now) {
      if (!playing) return;
      if (now - lastTick >= 55) {
        lastTick = now;
        nCur = Math.min(N_MAX, nCur + N_STEP);
        nSlider.value = String(nCur);
        render();
        if (nCur >= N_MAX) {
          stopPlay();
          return;
        }
      }
      rafId = requestAnimationFrame(stepAnim);
    }

    function computeMsAt(nVal) {
      if (curveCache.has(nVal)) return curveCache.get(nVal);
      const sub = ptsAll.subarray(0, nVal * 2);
      // Sample pooled std
      let mx = 0,
        my = 0;
      for (let i = 0; i < nVal; i++) {
        mx += sub[2 * i];
        my += sub[2 * i + 1];
      }
      mx /= nVal;
      my /= nVal;
      let vx = 0,
        vy = 0;
      for (let i = 0; i < nVal; i++) {
        vx += (sub[2 * i] - mx) ** 2;
        vy += (sub[2 * i + 1] - my) ** 2;
      }
      const sigHat = Math.sqrt(0.5 * ((vx + vy) / Math.max(1, nVal - 1)));
      const h = 1.15 * sigHat * Math.pow(nVal, -1.0 / 6.0);

      const t0 = performance.now();
      const raw = runFastSeededMeanShift(mod, sub, h, 0.5);
      const wasmMs = performance.now() - t0;

      // Align mode 0 -> mu1, mode 1 -> mu2
      const order = [];
      const used = new Uint8Array(raw.modes.length);
      for (const target of [mu1, mu2]) {
        let best = -1,
          bd = Infinity;
        for (let j = 0; j < raw.modes.length; j++) {
          if (used[j]) continue;
          const d = Math.hypot(raw.modes[j][0] - target[0], raw.modes[j][1] - target[1]);
          if (d < bd) {
            bd = d;
            best = j;
          }
        }
        if (best >= 0) {
          order.push(best);
          used[best] = 1;
        }
      }
      for (let j = 0; j < raw.modes.length; j++) if (!used[j]) order.push(j);
      const remap = new Int32Array(raw.modes.length);
      order.forEach((oldIdx, newIdx) => {
        remap[oldIdx] = newIdx;
      });
      const modes = order.map((oldIdx) => raw.modes[oldIdx]);
      const labels = new Int32Array(nVal);
      for (let i = 0; i < nVal; i++) labels[i] = remap[raw.labels[i]];

      // Hausdorff distance between estimated modes and true modes
      let hErr = 0;
      for (const m of modes) {
        const d = Math.min(
          Math.hypot(m[0] - mu1[0], m[1] - mu1[1]),
          Math.hypot(m[0] - mu2[0], m[1] - mu2[1])
        );
        if (d > hErr) hErr = d;
      }
      for (const tm of [mu1, mu2]) {
        let best = Infinity;
        for (const m of modes) {
          const d = Math.hypot(m[0] - tm[0], m[1] - tm[1]);
          if (d < best) best = d;
        }
        if (best > hErr) hErr = best;
      }

      let ok = 0;
      for (let i = 0; i < nVal; i++) {
        const m = modes[labels[i]];
        const mSide = m[0] - m[1] > 0 ? 1 : 0;
        const tSide = sub[2 * i] - sub[2 * i + 1] > 0 ? 1 : 0;
        if (mSide === tSide) ok++;
      }
      const out = { n: nVal, h, modes, labels, modeErr: hErr, acc: ok / nVal, wasmMs };
      curveCache.set(nVal, out);
      return out;
    }

    // Seed sparse anchor points across [N_MIN, N_MAX] so the convergence chart is immediately informative
    for (const anchor of [24, 56, 120, 216, 360, 568, 792, 1024]) computeMsAt(anchor);

    function renderMiniChart(x0, y0, w, h, title, ptsArr, yMin, yMax, color, fmt) {
      svg.appendChild(
        svgEl("rect", {
          x: x0,
          y: y0,
          width: w,
          height: h,
          rx: 6,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );
      const t = svgEl("text", {
        x: x0 + 10,
        y: y0 + 16,
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 10.2,
        "font-weight": 600,
        fill: "#0f172a",
      });
      t.textContent = title;
      svg.appendChild(t);

      const px0 = x0 + 34,
        pw = w - 46,
        pyTop = y0 + 26,
        pyBot = y0 + h - 22,
        ph = pyBot - pyTop;
      const mx = (nv) => px0 + ((nv - N_MIN) / (N_MAX - N_MIN)) * pw;
      const my = (yv) =>
        pyBot - Math.max(0, Math.min(1, (yv - yMin) / Math.max(yMax - yMin, 1e-9))) * ph;

      // Clean minimal L-axes with min/max ticks (no interior gridlines)
      svg.appendChild(
        svgEl("line", {
          x1: px0,
          y1: pyTop,
          x2: px0,
          y2: pyBot,
          stroke: "#cbd5e1",
          "stroke-width": 1.0,
        })
      );
      svg.appendChild(
        svgEl("line", {
          x1: px0,
          y1: pyBot,
          x2: px0 + pw,
          y2: pyBot,
          stroke: "#cbd5e1",
          "stroke-width": 1.0,
        })
      );
      for (const frac of [0, 1]) {
        const yv = yMin + frac * (yMax - yMin);
        const gy = my(yv);
        const yl = svgEl("text", {
          x: px0 - 5,
          y: (gy + 3).toFixed(1),
          "text-anchor": "end",
          "font-family": "JetBrains Mono,monospace",
          "font-size": 8.2,
          fill: "#64748b",
        });
        yl.textContent = fmt(yv);
        svg.appendChild(yl);
      }

      const poly = ptsArr.map(([nv, yv]) => `${mx(nv).toFixed(1)},${my(yv).toFixed(1)}`).join(" ");
      svg.appendChild(
        svgEl("polyline", {
          points: poly,
          fill: "none",
          stroke: color,
          "stroke-width": 1.9,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        })
      );

      const curX = mx(nCur);
      svg.appendChild(
        svgEl("line", {
          x1: curX.toFixed(1),
          y1: pyTop - 2,
          x2: curX.toFixed(1),
          y2: pyBot + 2,
          stroke: "#0f172a",
          "stroke-width": 1.1,
          "stroke-dasharray": "3 2",
          opacity: 0.65,
        })
      );
      const curPt = ptsArr.find(([nv]) => nv === nCur);
      if (curPt) {
        svg.appendChild(
          svgEl("circle", {
            cx: mx(curPt[0]).toFixed(1),
            cy: my(curPt[1]).toFixed(1),
            r: 4.3,
            fill: color,
            stroke: "#ffffff",
            "stroke-width": 1.4,
          })
        );
      }

      for (const nv of [N_MIN, N_MAX]) {
        const xl = svgEl("text", {
          x: mx(nv).toFixed(1),
          y: pyBot + 14,
          "text-anchor": nv === N_MIN ? "start" : "end",
          "font-family": "JetBrains Mono,monospace",
          "font-size": 8.2,
          fill: "#64748b",
        });
        xl.textContent = `n=${nv}`;
        svg.appendChild(xl);
      }
    }

    function render() {
      const frame = computeMsAt(nCur);
      const proj = mapProjector(-3.6, 3.6, -3.6, 3.6, 22, 36, 318, 236);
      svg.innerHTML = "";

      svg.appendChild(
        svgEl("rect", {
          x: 10,
          y: 10,
          width: 342,
          height: 274,
          rx: 7,
          fill: "#f8fafc",
          stroke: "#e2e8f0",
        })
      );
      const tL = svgEl("text", {
        x: 181,
        y: 28,
        "text-anchor": "middle",
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 11.0,
        "font-weight": 600,
        fill: "#0f172a",
      });
      tL.textContent = `Mean-Shift basins (n = ${nCur.toLocaleString()}, h = ${frame.h.toFixed(2)})`;
      svg.appendChild(tL);

      if (showContours) {
        for (const ring of contours) {
          const segs = ring.segs;
          const parts = [];
          for (let i = 0; i < segs.length; i += 4) {
            parts.push(
              `M${proj.px(segs[i]).toFixed(1)},${proj.py(segs[i + 1]).toFixed(1)}` +
                `L${proj.px(segs[i + 2]).toFixed(1)},${proj.py(segs[i + 3]).toFixed(1)}`
            );
          }
          svg.appendChild(
            svgEl("path", {
              d: parts.join(""),
              fill: "none",
              stroke: ring.saddle ? "#d97706" : "#94a3b8",
              "stroke-width": ring.saddle ? 1.35 : 0.8,
              "stroke-dasharray": ring.saddle ? "3 2" : "none",
              opacity: ring.saddle ? 0.78 : 0.42,
            })
          );
        }
      }

      if (showSep) {
        svg.appendChild(
          svgEl("line", {
            x1: proj.px(-3.35).toFixed(1),
            y1: proj.py(-3.35).toFixed(1),
            x2: proj.px(3.35).toFixed(1),
            y2: proj.py(3.35).toFixed(1),
            stroke: "#475569",
            "stroke-width": 1.35,
            "stroke-dasharray": "5 4",
            opacity: 0.8,
          })
        );
      }

      if (showRays) {
        const rayBuckets = new Map();
        for (let i = 0; i < nCur; i++) {
          const lbl = frame.labels[i];
          const m = frame.modes[lbl];
          if (!m) continue;
          const col = PALETTE[lbl % PALETTE.length];
          if (!rayBuckets.has(col)) rayBuckets.set(col, []);
          rayBuckets
            .get(col)
            .push(
              `M${proj.px(ptsAll[2 * i]).toFixed(1)},${proj.py(ptsAll[2 * i + 1]).toFixed(1)}` +
                `L${proj.px(m[0]).toFixed(1)},${proj.py(m[1]).toFixed(1)}`
            );
        }
        for (const [col, segs] of rayBuckets.entries()) {
          svg.appendChild(
            svgEl("path", {
              d: segs.join(""),
              fill: "none",
              stroke: col,
              "stroke-width": 0.6,
              opacity: 0.16,
            })
          );
        }
      }

      const rad = nCur > 600 ? 1.7 : nCur > 280 ? 2.1 : nCur > 120 ? 2.5 : 3.0;
      renderBatchedDots(svg, proj, ptsAll, nCur, frame.labels, rad);

      for (const mp of [mu1, mu2]) {
        svg.appendChild(
          svgEl("circle", {
            cx: proj.px(mp[0]).toFixed(1),
            cy: proj.py(mp[1]).toFixed(1),
            r: 6.8,
            fill: "none",
            stroke: "#0f172a",
            "stroke-width": 1.7,
          })
        );
      }
      const sx = proj.px(0),
        sy = proj.py(0);
      svg.appendChild(
        svgEl("path", {
          d: `M${(sx - 4).toFixed(1)},${(sy - 4).toFixed(1)}L${(sx + 4).toFixed(1)},${(sy + 4).toFixed(1)}M${(sx + 4).toFixed(1)},${(sy - 4).toFixed(1)}L${(sx - 4).toFixed(1)},${(sy + 4).toFixed(1)}`,
          stroke: "#0f172a",
          "stroke-width": 1.8,
          "stroke-linecap": "round",
        })
      );
      const sLbl = svgEl("text", {
        x: (sx + 7).toFixed(1),
        y: (sy - 5).toFixed(1),
        "font-family": "Inter,system-ui,sans-serif",
        "font-size": 9.2,
        "font-weight": 700,
        fill: "#0f172a",
      });
      sLbl.textContent = "x*";
      svg.appendChild(sLbl);

      for (let m = 0; m < frame.modes.length; m++) {
        const mx = proj.px(frame.modes[m][0]),
          my = proj.py(frame.modes[m][1]);
        svg.appendChild(
          svgEl("polygon", {
            points: `${mx.toFixed(1)},${(my - 5.2).toFixed(1)} ${(mx + 5.2).toFixed(1)},${my.toFixed(1)} ${mx.toFixed(1)},${(my + 5.2).toFixed(1)} ${(mx - 5.2).toFixed(1)},${my.toFixed(1)}`,
            fill: PALETTE[m % PALETTE.length],
            stroke: "#ffffff",
            "stroke-width": 1.4,
          })
        );
      }

      const sortedKeys = Array.from(curveCache.keys()).sort((a, b) => a - b);
      const errPts = sortedKeys.map((k) => [k, curveCache.get(k).modeErr]);
      const accPts = sortedKeys.map((k) => [k, curveCache.get(k).acc * 100]);
      const maxErr = Math.max(0.6, Math.ceil(Math.max(...errPts.map((p) => p[1])) * 5) / 5);
      renderMiniChart(
        366,
        10,
        304,
        132,
        "Mode Hausdorff error  max ‖m̂ − μ‖",
        errPts,
        0,
        maxErr,
        "#dc2626",
        (v) => v.toFixed(2)
      );
      renderMiniChart(
        366,
        152,
        304,
        132,
        "Boundary agreement (%)",
        accPts,
        Math.min(85, Math.floor(Math.min(...accPts.map((p) => p[1])) / 5) * 5),
        100,
        "#2563eb",
        (v) => `${v.toFixed(0)}%`
      );

      nLabel.textContent = `Sample n = ${nCur}`;
      statsBar.innerHTML =
        `<span><b>h</b> = ${frame.h.toFixed(2)}</span>` +
        `<span><b>modes</b> = ${frame.modes.length}</span>` +
        `<span><b>mode error</b> = ${frame.modeErr.toFixed(2)}</span>` +
        `<span><b>boundary</b> = ${(frame.acc * 100).toFixed(1)}%</span>` +
        `<span><b>wasm</b> = ${frame.wasmMs.toFixed(1)} ms</span>` +
        `<span class="aw-hint">rings = μⱼ, diamonds = m̂ⱼ, dashed = valley boundary</span>`;
    }

    render();
  }

  /* -------------------------------------------------------------------------
   * Auto-mount on initial load and Zensical navigation.instant page swaps
   * ---------------------------------------------------------------------- */
  function mountAll() {
    document.querySelectorAll("[data-app-widget]").forEach((host) => {
      if (host.dataset.awMounted === "1") return;
      host.dataset.awMounted = "1";
      const kind = host.getAttribute("data-app-widget");
      if (kind === "mean-shift") mountMeanShift(host);
      else if (kind === "ms-convergence") mountMsConvergence(host);
      else if (kind === "kde") mountKde(host);
      else if (kind === "spanner") mountSpanner(host);
      else if (kind === "cluster-tree") mountClusterTree(host);
      else if (kind === "rsl-convergence") mountRslConvergence(host);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(mountAll);
  }
})();
