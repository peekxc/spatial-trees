---
icon: lucide/play
title: Playground
hide:
  - toc
---

# Playground

--8<-- "docs/_includes/attribution.html"

<p class="mt-page-badges">
  <a class="mt-badge mt-badge-rust" href="https://github.com/peekxc/spatial-trees/tree/main/crates/spatial_trees-wasm/src" title="Rust module spatial_trees_wasm"><span class="mt-badge-key"></span><span class="mt-badge-val">spatial_trees-wasm</span></a>
--8<-- "docs/_includes/badges/wasm_playground.html"
</p>

Explore `spatial-trees` directly in the browser via the compiled Rust WebAssembly core (`spatial_trees-wasm`)—no server round-trips, zero Python runtime required. Click the canvas to add points, drag points to move them live, or Shift-click to remove them.

<div data-spatial-playground></div>

<script type="module" src="../javascripts/spatial-playground.js"></script>
